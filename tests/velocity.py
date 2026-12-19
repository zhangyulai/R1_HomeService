import numpy as np
from environments.scene import model
from tasks.mission import Mission
from tasks.experiment import write


def test_velocity():
    run = Mission(model(False, False), "walk")
    r = run.r
    r.phase = "VELOCITY_TEST"
    r.wait(0.64)
    report = []
    for request in [
        (0.23, 0, 0, 2.0),
        (0, 0.10, 0, 2.0),
        (0, -0.10, 0, 2.0),
        (-0.14, 0.0, 0.0, 1.0),
        (0, 0, 0.32, 2.0),
        (0, 0, 0, 1.2),
    ]:
        start = r.d.time
        run.velocity(*request)
        error = float(np.linalg.norm(r.footcenter - run.at[:2]))
        assert error < 0.025 and r.stable() and abs(r.yaw - run.at[2]) < 0.06
        report.append(
            dict(
                command=request,
                reference=run.at.tolist(),
                actual=[*r.footcenter, r.yaw],
                error_m=error,
                duration=r.d.time - start,
            )
        )
    return report


if __name__ == "__main__":
    import json

    print(json.dumps(test_velocity(), indent=2))
