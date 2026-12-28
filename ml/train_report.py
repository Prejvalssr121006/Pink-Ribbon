"""Reproduce the educational Mammographic Mass classifier with standard Python."""
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "mammographic_masses.data"
OUTPUT = HERE.parent / "dist" / "report.json"


def read_rows():
    rows = []
    with RAW.open(encoding="ascii", newline="") as stream:
        for ignored_assessment, *columns in csv.reader(stream):
            if "?" in columns[:-1]:
                continue
            age, shape, margin, density, label = map(int, columns)
            if not (18 <= age <= 96 and 1 <= shape <= 4 and 1 <= margin <= 5
                    and 1 <= density <= 4 and label in (0, 1)):
                raise ValueError("Unexpected feature or target in UCI data")
            rows.append(((age, shape, margin, density), label))
    if len(rows) != 831 or sum(y for x, y in rows) != 403:
        raise ValueError("Unexpected complete-case cohort")
    return rows


def in_test(profile):
    # Group identical profiles, ignoring the label. No patient IDs are available.
    key = ",".join(map(str, profile)).encode("ascii")
    return int(hashlib.sha256(key).hexdigest(), 16) % 5 == 0


def indices(profile, mean, sd):
    age, shape, margin, density = profile
    return ((0, 1), (1, (age - mean) / sd), (1 + shape, 1),
            (5 + margin, 1), (10 + density, 1))


def score(x, w):
    z = sum(w[i] * value for i, value in x)
    return 1 / (1 + math.exp(-z))


def fit(train):
    ages = [x[0] for x, y in train]
    mean, sd = statistics.mean(ages), statistics.pstdev(ages)
    encoded = [(indices(x, mean, sd), y) for x, y in train]
    # Full-batch gradient descent on summed binary log loss + 0.5 * ||w||^2.
    w = [0.0] * 15
    for _ in range(8000):
        grad = [0.0] + w[1:]  # Do not penalize the intercept.
        for x, y in encoded:
            err = score(x, w) - y
            for i, value in x:
                grad[i] += err * value
        if max(map(abs, grad)) / len(train) < 1e-7:
            break
        w = [v - g / len(train) for v, g in zip(w, grad)]
    return mean, sd, w


def evaluate(train, test, mean, sd, weights):
    positives, negatives = [], []
    for x, y in test:
        p = score(indices(x, mean, sd), weights)
        (positives if y else negatives).append(p)
    tp = sum(p >= 0.5 for p in positives)
    tn = sum(p < 0.5 for p in negatives)
    auc = sum((p > q) + 0.5 * (p == q) for p in positives for q in negatives)
    return dict(train=len(train), test=len(test), tp=tp, tn=tn, fp=len(negatives)-tn,
                fn=len(positives)-tp, sensitivity=tp/len(positives),
                specificity=tn/len(negatives), accuracy=(tp+tn)/len(test),
                auc=auc/(len(positives)*len(negatives)), threshold=0.5)


def main():
    rows = read_rows()
    test = [(x, y) for x, y in rows if in_test(x)]
    train = [(x, y) for x, y in rows if not in_test(x)]
    assert not ({x for x, y in train} & {x for x, y in test})
    mean, sd, w = fit(train)
    model = dict(intercept=w[0], ageMean=mean, ageSD=sd, ageWeight=w[1],
                 shape=[0]+w[2:6], margin=[0]+w[6:11], density=[0]+w[11:15],
                 metrics=evaluate(train, test, mean, sd, w),
                 source="https://doi.org/10.24432/C53K6Z", license="CC BY 4.0",
                 attribution="Elter, M. (2007). Mammographic Mass. UCI Machine Learning Repository.",
                 split="Held out identical feature profiles together by SHA-256 modulo 5.")
    for x, y in rows:
        age, shape, margin, density = x
        z = (model["intercept"] + (age-mean)/sd*model["ageWeight"]
             + model["shape"][shape] + model["margin"][margin] + model["density"][density])
        assert math.isclose(score(indices(x, mean, sd), w), 1/(1+math.exp(-z)))
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(model, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(model["metrics"], indent=2))


if __name__ == "__main__":
    main()
