
"""Read-only estimates in the flange frame from a stationary recorded grasp."""
import yaml


def kinematics(root):
    from src.calibration.kinematics import SerialChain

    path = root / "teleop/calibration/frames.yaml"
    robot = yaml.safe_load(path.read_text())["robot"]
    return SerialChain.from_urdf(
        path.parent / robot["urdf"],
        base_link=robot["base_link"],
        flange_link=robot["flange_link"],
        joint_names=robot["joint_names"],
    )
