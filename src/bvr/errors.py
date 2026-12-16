"""Public exception hierarchy for BVR."""


class BvrError(Exception):
    """Base class for expected BVR failures."""


class AudioLoadError(BvrError):
    """The input could not be decoded as audio."""


class ModelError(BvrError):
    """A required local model is missing, invalid, or unusable."""


class ModelChecksumError(ModelError):
    """A downloaded model does not match the pinned SHA-256."""


class ModelUnavailableError(ModelError):
    """A model is absent and automatic download is disabled."""


class GalleryError(BvrError):
    """Base class for voiceprint gallery failures."""


class ModelMismatchError(GalleryError):
    """The gallery and current embedding model are incompatible."""


class ProfileExistsError(GalleryError):
    """A profile already exists and replacement was not requested."""


class ProfileNotFoundError(GalleryError):
    """The requested speaker profile does not exist."""


class CalibrationError(BvrError):
    """Calibration input is malformed or cannot produce a threshold."""


class EnrollmentError(BvrError):
    """Enrollment audio is insufficient, inconsistent, or otherwise unusable."""
