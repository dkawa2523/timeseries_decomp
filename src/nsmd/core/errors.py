class NsmdError(RuntimeError):
    pass


class ConfigError(NsmdError):
    pass


class DomainCompatibilityError(NsmdError):
    pass
