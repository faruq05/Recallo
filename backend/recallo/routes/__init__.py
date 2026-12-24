from .account import bp as account_bp
from .admin import bp as admin_bp
from .chat import bp as chat_bp
from .library import bp as library_bp
from .mindmaps import bp as mindmaps_bp
from .pins import bp as pins_bp
from .research import bp as research_bp
from .study import bp as study_bp

blueprints = (chat_bp, study_bp, mindmaps_bp, library_bp, pins_bp, research_bp, account_bp, admin_bp)
