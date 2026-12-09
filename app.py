import hmac
import secrets
import click
from flask import Flask, abort, render_template, request, session
from werkzeug.middleware.proxy_fix import ProxyFix

from config import Config
from extensions import db, limiter, login_manager


def create_app(config=None):
    app = Flask(__name__)
    app.config.from_object(Config)
    if config:
        app.config.update(config)
    if not app.config.get("SECRET_KEY"):
        app.config["SECRET_KEY"] = secrets.token_hex(32)   # fine for local dev; set SECRET_KEY in production
        app.logger.warning("SECRET_KEY not set: using a temporary key (sessions reset on restart).")
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

    db.init_app(app)
    login_manager.init_app(app)
    limiter.init_app(app)

    from models import User
    from routes import bp
    app.register_blueprint(bp)

    @login_manager.user_loader
    def load_user(uid):
        return db.session.get(User, int(uid))

    # ---- CSRF: every POST must carry the per-session token
    def csrf_token():
        if "_csrf" not in session:
            session["_csrf"] = secrets.token_hex(16)
        return session["_csrf"]

    app.jinja_env.globals["csrf_token"] = csrf_token

    @app.context_processor
    def inject_today():
        from datetime import datetime
        return {"now_date": datetime.utcnow().strftime("%Y-%m-%d")}

    @app.before_request
    def csrf_protect():
        if request.method == "POST":
            sent = request.form.get("_csrf") or request.headers.get("X-CSRF-Token") or ""
            if not hmac.compare_digest(session.get("_csrf", ""), sent):
                abort(400)

    @app.after_request
    def headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        return resp

    for code, title, msg in [(400, "Request expired", "Your session timed out or the form was changed. Go back, refresh the page and try again."),
                             (403, "Not allowed", "Only the person who reported this case can do that."),
                             (404, "Page not found", "That page or case does not exist."),
                             (413, "File too large", "Photos must be under 12 MB in total."),
                             (429, "Slow down a little", "Too many attempts. Wait a minute and try again.")]:
        app.register_error_handler(code, lambda e, c=code, t=title, m=msg: (render_template("error.html", code=c, title=t, msg=m), c))

    with app.app_context():
        db.create_all()
        _bootstrap_admin(app)

    @app.cli.command("create-admin")
    @click.argument("username")
    @click.argument("email")
    @click.password_option()
    def create_admin(username, email, password):
        """Create an admin account: flask create-admin NAME EMAIL"""
        u = User(username=username, email=email.lower(), role="admin")
        u.set_password(password)
        db.session.add(u)
        db.session.commit()
        click.echo(f"Admin '{username}' created.")

    @app.cli.command("seed-demo")
    @click.option("--n", default=160, help="Number of demo cases")
    def seed_demo_cmd(n):
        """Fill the dashboard with clearly-labelled synthetic cases (no photos, no real people)."""
        from seed import seed_demo
        click.echo(f"Added {seed_demo(n)} demo cases. Toggle 'Include demo data' on the Analytics page.")

    @app.cli.command("clear-demo")
    def clear_demo_cmd():
        from seed import clear_demo
        click.echo(f"Removed {clear_demo()} demo cases.")

    return app


def _bootstrap_admin(app):
    from models import User
    name, pw = app.config.get("ADMIN_USERNAME"), app.config.get("ADMIN_PASSWORD")
    if name and pw and not User.query.filter_by(username=name).first():
        u = User(username=name, email=app.config["ADMIN_EMAIL"], role="admin")
        u.set_password(pw)
        db.session.add(u)
        db.session.commit()


app = create_app()

if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
