"""Read-only dependency probe: numerical diagnostic fields do not feed speeds/fits."""
from copy import deepcopy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[5]
ISO = ROOT / "new_paper_calculations/26-10-27/isothermal"
sys.path[:0] = [str(ISO), str(ROOT)]
import numpy as np
import _iso_common as common
import _iso_xi as xi

out = {}
for panel, fitted_xi in (("highT", 0.74), ("lowT", -0.57)):
    analytic = common.load(ISO / panel / f"isothermal-{panel}-analytic.npy")
    numerical = common.load(ISO / panel / f"isothermal-{panel}-numerical.npy")
    cache = xi.build_cache(analytic)
    poisoned = deepcopy(numerical)
    count = 0
    for record in poisoned["records"].flat:
        if record and record.get("accepted"):
            count += 1
            for field in ("I1_num", "I2_num", "xi_profile", "xi_profile_inf"):
                assert field in record
                record[field] = float("nan")
    before = xi.effective_xi(cache, numerical)
    after = xi.effective_xi(cache, poisoned)
    effective_identical = bool(np.array_equal(before, after, equal_nan=True))
    offsets_before = xi.contour_offsets(cache, numerical, fitted_xi, [100, 500, 1000], check_source=False)
    offsets_after = xi.contour_offsets(cache, poisoned, fitted_xi, [100, 500, 1000], check_source=False)
    offsets_identical = bool(np.array_equal(offsets_before, offsets_after, equal_nan=True))
    assert effective_identical and offsets_identical
    out[panel] = dict(
        accepted_numerical_records_poisoned=count,
        poisoned_fields=["I1_num", "I2_num", "xi_profile", "xi_profile_inf"],
        numerical_speed_array_identical=bool(np.array_equal(numerical["speed_m_s"], poisoned["speed_m_s"], equal_nan=True)),
        effective_xi_array_identical=effective_identical,
        contour_offset_array_identical=offsets_identical,
        checked_xi=fitted_xi,
        checked_levels_m_s=[100, 500, 1000],
        note="Only in-memory copies were altered. Cache hash check bypassed for a dependency test, not an EOS validation.",
    )

path = Path(__file__).with_name("dependency-trace.json")
path.write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
