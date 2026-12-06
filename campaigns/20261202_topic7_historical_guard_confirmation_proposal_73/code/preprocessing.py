"""Data, window, metric, Ridge, and LSTM primitives for B/A.

The LCL half-hour timestamp is treated as the end of its interval. All
calendar features are derived from the source clock exactly as published.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_key, '2')

LOOKBACK = 168
HORIZON = 24
HALF_HOUR = pd.Timedelta(minutes=30)
SEEDS = (17, 29, 43)
LEARNING_RATES = (0.0001, 0.0003, 0.001)
ALPHAS = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
MAX_UPDATES = 4096
VALIDATION_EVERY = 64
PATIENCE_CHECKS = 10


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def append_jsonl(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


@dataclass(frozen=True)
class EnergyScale:
    mean: float
    std: float
    observed_hours: int
    start_inclusive: str
    end_exclusive: str

    def transform(self, values):
        values = np.asarray(values, dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError('Cannot transform nonfinite values')
        return (values - self.mean) / self.std

    def inverse(self, values):
        values = np.asarray(values, dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError('Cannot invert nonfinite values')
        return self.mean + self.std * values

    def to_dict(self):
        return asdict(self)


def fit_scale(frame, start_inclusive, end_exclusive):
    labels = frame['hour_start'].to_numpy(dtype=str)
    values = frame['energy_kWh'].to_numpy(dtype=np.float64)
    observed = frame['observed_mask'].to_numpy(dtype=bool)
    mask = (labels >= start_inclusive) & (labels < end_exclusive) & observed
    sample = values[mask]
    if len(sample) < 2 or not np.isfinite(sample).all():
        raise ValueError('Scale needs finite observed training hours')
    mean = float(np.mean(sample, dtype=np.float64))
    std = float(np.std(sample, ddof=0, dtype=np.float64))
    if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
        raise ValueError('Invalid energy scale')
    return EnergyScale(mean, std, int(len(sample)), start_inclusive, end_exclusive)


def stream_lcl_households(archive, wanted_households):
    archive = Path(archive)
    wanted = list(wanted_households)
    maximum = max(wanted)
    command = ['unzip', '-p', str(archive), 'CC_LCL-FullData.csv']
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    frames = []
    seen = []
    try:
        for chunk in pd.read_csv(process.stdout, chunksize=500000, header=0,
                                 names=['LCLid', 'stdorToU', 'DateTime', 'kwh']):
            chunk['LCLid'] = chunk['LCLid'].astype(str)
            done = False
            for household, group in chunk.groupby('LCLid', sort=False):
                if household in wanted:
                    frames.append(group.copy())
                    if household not in seen:
                        seen.append(household)
                if household > maximum:
                    done = True
                    break
            if done:
                break
    finally:
        if process.poll() is None:
            process.kill()
    if sorted(seen) != sorted(wanted):
        raise ValueError(f'Missing requested households: wanted={wanted}, seen={seen}')
    combined = pd.concat(frames, ignore_index=True)
    return {household: combined[combined['LCLid'] == household].copy() for household in wanted}


def build_hourly_table(halfhours, convention):
    """Rebuild hourly energy from half-hour interval labels.

    convention=end: a timestamp denotes the interval (t-30m, t].
    convention=start: a timestamp denotes the interval [t, t+30m).
    """
    if convention not in ('start', 'end'):
        raise ValueError('convention must be start or end')
    table = halfhours.copy()
    table['timestamp'] = pd.to_datetime(table['DateTime'], errors='coerce')
    raw = table['kwh'].astype(str).str.strip().replace({'': None, 'null': None, 'NULL': None, 'NaN': None})
    table['kwh'] = pd.to_numeric(raw, errors='coerce')
    invalid_time = int(table['timestamp'].isna().sum())
    if invalid_time:
        table = table[table['timestamp'].notna()].copy()
    boundary_bad = ~(table['timestamp'].dt.second.eq(0) & table['timestamp'].dt.minute.isin((0, 30)))
    off_boundary_rows = int(boundary_bad.sum())
    if off_boundary_rows:
        table = table.loc[~boundary_bad].copy()
    if table.empty:
        raise ValueError('No valid half-hour timestamp rows')
    duplicate_count = int(table['timestamp'].duplicated(keep=False).sum())
    if duplicate_count:
        duplicate_rows = table[table['timestamp'].duplicated(keep=False)]
        unequal = duplicate_rows.groupby('timestamp')['kwh'].nunique(dropna=False)
        if (unequal > 1).any():
            raise ValueError('Duplicate timestamps with conflicting energy values')
        before = len(table)
        table = table.drop_duplicates(subset=['timestamp', 'kwh'], keep='first').reset_index(drop=True)
        duplicate_count = before - len(table)
    table['interval_start'] = table['timestamp'] - HALF_HOUR if convention == 'end' else table['timestamp']
    table['hour_start'] = table['interval_start'].dt.floor('h')
    table['half_index'] = table['timestamp'].dt.minute // 30
    grouped = table.groupby('hour_start', sort=True)
    counts = grouped.size()
    unique_half = grouped['half_index'].nunique()
    sums = grouped['kwh'].sum(min_count=1)
    invalid = grouped['kwh'].apply(lambda values: bool((~np.isfinite(values)).any() or (values < 0).any()))
    observed_group = (counts == 2) & (unique_half == 2) & (~invalid)
    first_hour = table['hour_start'].min()
    day_start = first_hour.normalize()
    last_hour = table['hour_start'].max()
    day_end = last_hour.normalize() + pd.Timedelta(days=1)
    index = pd.date_range(day_start, day_end, inclusive='left', freq='h')
    energy = pd.Series(np.nan, dtype=np.float64, index=index)
    valid_hours = observed_group.index[observed_group]
    energy.loc[valid_hours] = sums.loc[valid_hours].astype(np.float64)
    values = energy.to_numpy(dtype=np.float64)
    observed = np.isfinite(values)
    input_values = np.full(len(index), np.nan, dtype=np.float64)
    imputed = np.zeros(len(index), dtype=bool)
    age = np.full(len(index), -1, dtype=np.int16)
    for position in range(len(index)):
        if observed[position]:
            input_values[position] = values[position]
            age[position] = 0
        elif position > 0 and observed[position - 1]:
            input_values[position] = values[position - 1]
            imputed[position] = True
            age[position] = 1
    frame = pd.DataFrame({
        'hour_start': index.strftime('%Y-%m-%dT%H:%M:%S'),
        'energy_kWh': values,
        'observed_mask': observed,
        'input_energy_kWh': input_values,
        'input_imputed_mask': imputed,
        'input_source_age_hours': age,
        'halfhour_rows': counts.reindex(index).fillna(0).to_numpy(dtype=np.int64),
        'unique_halfhours': unique_half.reindex(index).fillna(0).to_numpy(dtype=np.int64),
    })
    summary = {
        'convention': convention,
        'first_halfhour_source_clock': table['timestamp'].min().strftime('%Y-%m-%dT%H:%M:%S'),
        'last_halfhour_source_clock': table['timestamp'].max().strftime('%Y-%m-%dT%H:%M:%S'),
        'halfhour_rows': int(len(table)),
        'calendar_hours': int(len(frame)),
        'observed_hours': int(observed.sum()),
        'observed_fraction': float(observed.mean()),
        'input_available_hours': int(np.isfinite(input_values).sum()),
        'input_imputed_hours': int(imputed.sum()),
        'negative_or_nonfinite_rows': int(sum(invalid)),
        'duplicate_rows_dropped_exact': duplicate_count,
        'invalid_timestamp_rows': invalid_time,
        'off_boundary_rows_dropped': off_boundary_rows,
    }
    return frame, summary


def freeze_split_bounds(frame, required_days=365):
    labels = pd.to_datetime(frame['hour_start'], format='%Y-%m-%dT%H:%M:%S')
    start = labels.iloc[0]
    end = labels.iloc[-1] + pd.Timedelta(hours=1)
    if start.time() != datetime.min.time() or end.time() != datetime.min.time():
        raise ValueError('Full-day boundaries required')
    days = int((end - start) / pd.Timedelta(days=1))
    if days < required_days:
        raise ValueError('Insufficient days')
    train_end = start + pd.Timedelta(days=int(math.floor(0.6 * days)))
    validation_end = start + pd.Timedelta(days=int(math.floor(0.8 * days)))
    return {
        'start_inclusive': start.strftime('%Y-%m-%dT%H:%M:%S'),
        'train_end_exclusive': train_end.strftime('%Y-%m-%dT%H:%M:%S'),
        'validation_end_exclusive': validation_end.strftime('%Y-%m-%dT%H:%M:%S'),
        'test_end_exclusive': end.strftime('%Y-%m-%dT%H:%M:%S'),
        'total_calendar_days': days,
        'train_calendar_days': int((train_end - start) / pd.Timedelta(days=1)),
        'validation_calendar_days': int((validation_end - train_end) / pd.Timedelta(days=1)),
        'test_calendar_days': int((end - validation_end) / pd.Timedelta(days=1)),
    }


def _window_flags(input_energy, observed):
    n = len(input_energy)
    input_ok = np.zeros(n, dtype=bool)
    target_ok = np.zeros(n, dtype=bool)
    for origin in range(LOOKBACK, n - HORIZON + 1):
        input_ok[origin] = bool(np.isfinite(input_energy[origin - LOOKBACK:origin]).all())
        target_ok[origin] = bool(observed[origin:origin + HORIZON].all())
    return input_ok, target_ok


def build_windows(frame, bounds):
    labels = pd.to_datetime(frame['hour_start'], format='%Y-%m-%dT%H:%M:%S')
    input_ok, target_ok = _window_flags(frame['input_energy_kWh'].to_numpy(dtype=np.float64), frame['observed_mask'].to_numpy(dtype=bool))
    boundaries = [pd.Timestamp(bounds['start_inclusive']), pd.Timestamp(bounds['train_end_exclusive']), pd.Timestamp(bounds['validation_end_exclusive']), pd.Timestamp(bounds['test_end_exclusive'])]
    output = {}
    for part, start, end in zip(('train', 'validation', 'test'), boundaries[:-1], boundaries[1:]):
        positions = []
        if part == 'train':
            for origin in range(LOOKBACK, len(labels) - HORIZON + 1):
                if labels.iloc[origin] < start or labels.iloc[origin + HORIZON - 1] >= end:
                    continue
                if input_ok[origin] and target_ok[origin]:
                    positions.append(origin)
        else:
            candidate = start
            while candidate + pd.Timedelta(hours=HORIZON) <= end:
                origin = int(labels.searchsorted(candidate))
                if origin >= len(labels) or labels.iloc[origin] != candidate:
                    raise ValueError(f'Missing daily origin {candidate}')
                if input_ok[origin] and target_ok[origin]:
                    positions.append(origin)
                candidate += pd.Timedelta(days=1)
        positions = np.asarray(positions, dtype=np.int64)
        output[part] = pd.DataFrame({
            'origin_pos': positions,
            'origin_source_clock': [labels.iloc[int(p)].strftime('%Y-%m-%dT%H:%M:%S') for p in positions],
            'partition': part,
            'input_imputed_hours': [int(frame['input_imputed_mask'].to_numpy(dtype=bool)[int(p)-LOOKBACK:int(p)].sum()) for p in positions],
        })
    summary = {}
    for index, part in enumerate(('train', 'validation', 'test')):
        calendar_days = int((boundaries[index + 1] - boundaries[index]) / pd.Timedelta(days=1))
        count = int(len(output[part]))
        summary[part] = {'calendar_days': calendar_days, 'valid_origins': count, 'coverage': count / calendar_days if calendar_days else 0.0}
    train_daily = output['train'][pd.to_datetime(output['train']['origin_source_clock']).dt.hour == 0].reset_index(drop=True)
    return output, train_daily, summary


def materialize_energy(frame, origins):
    origins = np.asarray(list(origins), dtype=np.int64)
    if origins.ndim != 1 or not len(origins) or np.any(origins < LOOKBACK):
        raise ValueError('Invalid origins')
    inputs = frame['input_energy_kWh'].to_numpy(dtype=np.float64)
    targets = frame['energy_kWh'].to_numpy(dtype=np.float64)
    observed = frame['observed_mask'].to_numpy(dtype=bool)
    X = np.empty((len(origins), LOOKBACK), dtype=np.float64)
    Y = np.empty((len(origins), HORIZON), dtype=np.float64)
    for row, origin in enumerate(origins):
        if not observed[origin:origin + HORIZON].all():
            raise ValueError('Unobserved target in selected window')
        X[row] = inputs[origin - LOOKBACK:origin]
        Y[row] = targets[origin:origin + HORIZON]
    if not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError('Nonfinite selected window')
    return X, Y


def build_phase_features(frame):
    labels = pd.to_datetime(frame['hour_start'], format='%Y-%m-%dT%H:%M:%S')
    hour = 2.0 * math.pi * labels.dt.hour.to_numpy(dtype=np.float64) / 24.0
    dow = 2.0 * math.pi * labels.dt.dayofweek.to_numpy(dtype=np.float64) / 7.0
    return np.stack([np.sin(hour), np.cos(hour), np.sin(dow), np.cos(dow)], axis=1)


def materialize_inputs(frame, origins, phase_features=False):
    origins = np.asarray(list(origins), dtype=np.int64)
    energy = frame['input_energy_kWh'].to_numpy(dtype=np.float64)
    phase = build_phase_features(frame)
    channels = 5 if phase_features else 1
    X = np.empty((len(origins), LOOKBACK, channels), dtype=np.float64)
    for row, origin in enumerate(origins):
        X[row, :, 0] = energy[origin - LOOKBACK:origin]
        if phase_features:
            X[row, :, 1:] = phase[origin - LOOKBACK:origin]
    if not np.isfinite(X).all():
        raise ValueError('Nonfinite model inputs')
    return X


def forecast_metrics(y_true, y_pred):
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    if y.shape != p.shape or y.ndim != 2 or y.shape[1] != HORIZON or not len(y):
        raise ValueError('Expected equal N x 24 arrays')
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError('Finite arrays required')
    e = p - y
    daily = np.sum(p - y, axis=1, dtype=np.float64)
    return {
        'origins': int(len(y)),
        'points': int(y.size),
        'hourly_MAE_kWh': float(np.mean(np.abs(e))),
        'hourly_RMSE_kWh': float(np.sqrt(np.mean(e * e))),
        'daily_total_MAE_kWh': float(np.mean(np.abs(daily))),
        'daily_total_signed_mean_kWh': float(np.mean(daily)),
        'hourly_signed_mean_kWh': float(np.mean(e)),
        'negative_prediction_fraction': float(np.mean(p < 0)),
    }


def horizon_metrics(y_true, y_pred):
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    errors = p - y
    return [{
        'horizon_hour': h + 1,
        'MAE_kWh': float(np.mean(np.abs(errors[:, h]))),
        'RMSE_kWh': float(np.sqrt(np.mean(errors[:, h] ** 2))),
        'bias_kWh': float(np.mean(errors[:, h])),
    } for h in range(HORIZON)]


def grouped_metrics(y_true, y_pred, origins):
    dates = pd.DatetimeIndex(pd.to_datetime(origins))
    output = {'all': forecast_metrics(y_true, y_pred), 'by_horizon': horizon_metrics(y_true, y_pred)}
    for month in sorted(set(dates.strftime('%Y-%m'))):
        mask = dates.strftime('%Y-%m') == month
        output['month_' + month] = forecast_metrics(y_true[mask], y_pred[mask])
    return output


def fit_ridge(X, Y, scale, alpha):
    from sklearn.linear_model import Ridge
    model = Ridge(alpha=float(alpha), fit_intercept=True, solver='svd')
    model.fit(scale.transform(X), scale.transform(Y))
    return model


def ridge_predict(model, X, scale):
    return scale.inverse(model.predict(scale.transform(X)))


def make_lstm(torch_module, input_channels):
    torch = torch_module
    class LSTM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = torch.nn.LSTM(input_size=input_channels, hidden_size=128, num_layers=1, batch_first=True, bias=True, dropout=0.0)
            self.head = torch.nn.Linear(128, HORIZON, bias=True)
        def forward(self, x):
            if x.ndim != 3 or tuple(x.shape[1:]) != (LOOKBACK, input_channels):
                raise ValueError('Unexpected LSTM input shape')
            z, _ = self.lstm(x)
            return self.head(z[:, -1, :])
    return LSTM()


def state_digest(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        array = value.detach().cpu().contiguous()
        digest.update(name.encode('utf-8'))
        digest.update(str(tuple(array.shape)).encode('ascii'))
        digest.update(array.numpy().tobytes())
    return digest.hexdigest()


def _predict_array(torch, model, x, batch_size=128):
    model.eval()
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(x[start:start + batch_size].astype(np.float32)).cuda()
            chunks.append(model(batch).cpu().numpy().astype(np.float64))
    return np.concatenate(chunks, axis=0)


def train_lstm(torch, X_train, Y_train, X_val, Y_val, scale, input_channels, target_mode, learning_rate, seed, output_dir, ridge_train=None, ridge_val=None, max_updates=MAX_UPDATES, validation_every=VALIDATION_EVERY, patience_checks=PATIENCE_CHECKS):
    from torch.utils.data import DataLoader, TensorDataset
    if target_mode not in ('direct', 'ridge_residual'):
        raise ValueError('Unknown target mode')
    if X_train.shape[1:] != (LOOKBACK, input_channels) or X_val.shape[1:] != (LOOKBACK, input_channels):
        raise ValueError('Input shape mismatch')
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True); torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False; torch.set_num_threads(2)
    model = make_lstm(torch, input_channels).cuda()
    initial_digest = state_digest(model)
    train = X_train.copy().astype(np.float64)
    validation = X_val.copy().astype(np.float64)
    train[:, :, 0] = scale.transform(train[:, :, 0])
    validation[:, :, 0] = scale.transform(validation[:, :, 0])
    if target_mode == 'direct':
        target = scale.transform(Y_train)
        ridge_val_pred = None
    else:
        if ridge_train is None or ridge_val is None:
            raise ValueError('Ridge predictions required for residual mode')
        target = (Y_train - ridge_train) / scale.std
        ridge_val_pred = np.asarray(ridge_val, dtype=np.float64)
    x_tensor = torch.from_numpy(train.astype(np.float32))
    y_tensor = torch.from_numpy(target.astype(np.float32))
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(x_tensor, y_tensor, torch.arange(len(x_tensor))), batch_size=128, shuffle=True, generator=generator, drop_last=False, num_workers=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, amsgrad=False)
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best = None
    best_update = -1
    best_epoch = None
    bad_checks = 0
    updates = 0
    order_digest = hashlib.sha256()
    started = time.perf_counter()
    epoch = 0
    stop = False
    while updates < max_updates and not stop:
        epoch += 1
        model.train()
        for xb, yb, ids in loader:
            if updates >= max_updates:
                stop = True
                break
            model.train()
            if updates == 0:
                order_digest.update(ids.numpy().tobytes())
            xb = xb.cuda(); yb = yb.cuda()
            optimizer.zero_grad(set_to_none=True)
            prediction = model(xb)
            loss = torch.mean(torch.abs(prediction - yb))
            if not bool(torch.isfinite(loss)):
                raise RuntimeError('Nonfinite training loss')
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, norm_type=2)
            if not math.isfinite(float(gradient)):
                raise RuntimeError('Nonfinite gradient')
            optimizer.step()
            updates += 1
            if updates % validation_every == 0 or updates == max_updates:
                normalized = _predict_array(torch, model, validation)
                if target_mode == 'direct':
                    final_prediction = scale.inverse(normalized)
                else:
                    final_prediction = ridge_val_pred + scale.std * normalized
                metrics = forecast_metrics(Y_val, final_prediction)
                row = {'update': updates, 'epoch': epoch, 'loss_batch_mean': float(loss), 'validation_hourly_MAE_kWh': metrics['hourly_MAE_kWh'], 'validation_hourly_RMSE_kWh': metrics['hourly_RMSE_kWh'], 'validation_daily_total_MAE_kWh': metrics['daily_total_MAE_kWh']}
                history.append(row)
                if best is None or metrics['hourly_MAE_kWh'] < best['metrics']['hourly_MAE_kWh']:
                    best = {'metrics': metrics, 'state': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 'prediction': final_prediction.copy()}
                    best_update = updates; best_epoch = epoch; bad_checks = 0
                else:
                    bad_checks += 1
                if bad_checks >= patience_checks:
                    stop = True
                    break
    if best is None:
        raise RuntimeError('No validation checkpoint selected')
    model.load_state_dict(best['state'])
    final_digest = state_digest(model)
    torch.save(best['state'], output_dir / 'model_state.pt')
    pd.DataFrame(history).to_csv(output_dir / 'validation_history.csv', index=False)
    np.save(output_dir / 'validation_prediction.npy', best['prediction'].astype(np.float64), allow_pickle=False)
    metadata = {
        'input_channels': input_channels,
        'target_mode': target_mode,
        'learning_rate': learning_rate,
        'seed': seed,
        'optimizer_updates': updates,
        'selected_update': best_update,
        'selected_epoch_equivalent': best_epoch,
        'validation_checks': len(history),
        'initial_weight_digest': initial_digest,
        'selected_weight_digest': final_digest,
        'first_epoch_order_digest': order_digest.hexdigest(),
        'train_origins': int(len(X_train)),
        'validation_origins': int(len(X_val)),
        'trainable_parameters': int(sum(p.numel() for p in model.parameters())),
        'wall_seconds': time.perf_counter() - started,
        'peak_allocated_bytes': int(torch.cuda.max_memory_allocated()),
        'peak_reserved_bytes': int(torch.cuda.max_memory_reserved()),
        'device': torch.cuda.get_device_name(0),
        'torch': str(torch.__version__),
        'precision': 'FP32_no_AMP',
        'test_evaluated': False,
        'checkpoint_sha256': sha256_file(output_dir / 'model_state.pt'),
        'selected_validation_metrics': best['metrics'],
    }
    write_json(output_dir / 'run.json', metadata)
    del model, optimizer, loader
    torch.cuda.empty_cache()
    return metadata, best['prediction']
