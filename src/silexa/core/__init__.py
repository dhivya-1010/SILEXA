"""Core Silexa modules"""

from .config import SilexaConfig, default_config
from .interpreter import SilentSpeechInterpreter

__all__ = ['SilexaConfig', 'default_config', 'SilentSpeechInterpreter']
