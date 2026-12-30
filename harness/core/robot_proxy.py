"""Station exceptions exposed to the optional legacy worker."""


class RobotError(Exception):
    """A robot call failed."""


class NotExecuted(RobotError):
    """The requested motion did not start."""


class Blocked(RobotError):
    """An operation was blocked."""


class Dropped(RobotError):
    """The gripper lost the workpiece."""
