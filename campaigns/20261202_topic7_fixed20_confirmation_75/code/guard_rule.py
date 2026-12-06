"""Ablate a single disjoint historical fold veto while retaining the H31 fallbacks."""


def two_window(old):
    if old['mode'] == 'blend' or old.get('reason') == 'insufficient pretest fold support':
        return {**old, 'decision': 'same_as_h31'}
    intervals = old['intervals']
    if len(intervals) != 5:
        raise ValueError('The two-window rule requires five supported folds')
    usable = [item for item in intervals if item is not None]
    for weight in sorted({0.0, *(a for a, b in usable)}):
        covering = [i + 1 for i, item in enumerate(intervals) if item is not None and item[0] <= weight <= item[1]]
        if len(covering) >= 4:
            return {'mode': 'blend', 'weight': weight, 'intervals': intervals, 'covered_folds': covering,
                    'decision': 'newly_allowed_one_fold_exception'}
    return {**old, 'decision': 'same_as_h31_confirmed'}


def synthetic():
    base = {'mode':'reference','weight':None}
    assert two_window({**base, 'reason':'insufficient pretest fold support'})['mode'] == 'reference'
    feasible = [[0.0, 1.0], None, [0.2, 0.8], [0.3, 0.9], [0.1, 0.9]]
    assert two_window({**base, 'intervals':feasible})['weight'] == 0.3
    incompatible = [[0., .3], [0., .3], [0.6, 1.], [0.6, 1.], [0., 1.]]
    assert two_window({**base, 'intervals':incompatible})['mode'] == 'reference'
    blend = {'mode':'blend','weight':0.28,'intervals':[[.28, 1.]]*5}
    assert two_window(blend)['weight'] == .28
    return {'status':'passed','cases':['original blend','unsupported history','single historical veto','two incompatible windows']}
