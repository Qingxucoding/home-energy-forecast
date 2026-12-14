"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const root = path.join(__dirname, "..");
const acceptance = JSON.parse(fs.readFileSync(path.join(root, "evidence", "h33-acceptance.json"), "utf8"));
const total = values => values.reduce((a, b) => a + b, 0);
const positive = value => Math.max(0.02, value);
const seeds = [17, 29, 43];
const households = {};
for (const [homeIndex, name] of ["synthetic-A", "synthetic-B"].entries()) {
  const policy = {mode: "blend", weight: 0.12};
  const examples = [1, 2, 3].map(day => {
    const hours = Array.from({length: 24}, (_, hour) => hour);
    const pulse = (hour, center, width) => Math.exp(-((hour - center) ** 2) / width);
    const baseline = hours.map(hour => 0.28 + 0.29 * pulse(hour, 7, 7) + 0.53 * pulse(hour, 19, 10));
    const actual = hours.map(hour => positive(0.22 + 0.32 * pulse(hour, 6 + homeIndex, 5)
      + (0.49 + day * 0.08) * pulse(hour, 18 + homeIndex, 7) + 0.035 * Math.sin(hour * 2 + day)));
    const variants = {};
    for (const seed of seeds) {
      const h23 = hours.map(hour => positive(0.22 + 0.36 * pulse(hour, 7 + homeIndex, 6)
        + (0.51 + day * 0.06) * pulse(hour, 18, 9) + 0.04 * Math.sin((hour + seed) * 0.7)));
      const shape = baseline.map(value => value * total(h23) / total(baseline));
      const blend = weight => h23.map((value, index) => (1 - weight) * value + weight * shape[index]);
      const fixed20 = blend(0.2);
      assert(Math.abs(total(h23) - total(fixed20)) < 1e-10);
      variants[seed] = {
        fixed20, h23, h31: blend(policy.weight),
        g3: h23.map(value => value * total(baseline) / total(h23)),
      };
    }
    return {origin: "2000-01-0" + day + "T00:00", actual, baseline, seeds: variants};
  });
  households[name] = {examples, policy};
}

const payload = {
  data_kind: "synthetic_fixture",
  households,
  summary: {
    origins: acceptance.origins,
    vs_218: [acceptance.hourly_mae_gain_vs_218],
    vs_h31: [acceptance.hourly_mae_gain_vs_h31],
    ci95_218: acceptance.paired_ci95_vs_218,
    ci95_h31: acceptance.paired_ci95_vs_h31,
  },
};
const template = fs.readFileSync(path.join(__dirname, "demo.template.html"), "utf8").replaceAll("\r\n", "\n");
const token = "__FROZEN_PAYLOAD__";
assert.equal(template.split(token).length, 2);
const sanitized = JSON.stringify(payload).replaceAll("<", "\\u003c");
const output = template.replace(token, () => sanitized).trimEnd() + "\n";
const target = path.join(__dirname, "index.html");
if (process.argv.includes("--check")) {
  assert.equal(fs.readFileSync(target, "utf8").replaceAll("\r\n", "\n"), output);
  console.log("Offline demo matches the deterministic synthetic build.");
} else {
  fs.writeFileSync(target, output, "utf8");
}
