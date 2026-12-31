"""Flask blueprints for DiGiTerra. Register in app.py with register_blueprints(app)."""

from python_scripts import config

from .assets import bp as assets_bp
from .exploration import bp as exploration_bp
from .guided import bp as guided_bp
from .join import bp as join_bp
from .main import bp as main_bp
from .modeling import bp as modeling_bp
from .past_values import bp as past_values_bp
from .prediction import bp as prediction_bp
from .preprocess import bp as preprocess_bp
from .report import bp as report_bp
from .run_code import bp as run_code_bp
from .system import bp as system_bp
from .table_view import bp as table_view_bp
from .upload import bp as upload_bp
from .what_if import bp as what_if_bp


def register_blueprints(app):
    """Register all blueprints.

    When URL_PREFIX is set, each blueprint is registered at the root and at the prefix, so both
    forms of every route answer.
    """
    prefix = config.URL_PREFIX or None
    blueprints = [
        main_bp,
        upload_bp,
        exploration_bp,
        past_values_bp,
        preprocess_bp,
        modeling_bp,
        prediction_bp,
        assets_bp,
        guided_bp,
        system_bp,
        table_view_bp,
        report_bp,
        run_code_bp,
        join_bp,
        what_if_bp,
    ]
    for bp in blueprints:
        app.register_blueprint(bp, url_prefix=None)
        if prefix:
            app.register_blueprint(bp, url_prefix=prefix, name=f"{bp.name}_prefixed")
