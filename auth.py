"""
Authentication module for the Crop Disease Predictor app.

Handles user registration, login, logout, forgot/reset password,
and an admin dashboard. User credentials are persisted in a local
SQLite database (users.db). Passwords are hashed with Werkzeug's
generate_password_hash (PBKDF2) before being saved.

Admin: the very first registered user (id = 1) is automatically the admin.
"""

import os
import sqlite3
from datetime import datetime
from functools import wraps

from flask import (
    Blueprint, render_template, request, redirect,
    url_for, session, flash, jsonify
)
from werkzeug.security import generate_password_hash, check_password_hash

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH  = os.path.join(BASE_DIR, 'users.db')

auth_bp = Blueprint('auth', __name__)


# ── Database helpers ────────────────────────────────────────────────────────

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create tables if they don't already exist."""
    conn = get_db_connection()
    conn.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            username      TEXT UNIQUE NOT NULL,
            email         TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at    TEXT NOT NULL,
            last_login    TEXT
        )
    ''')
    conn.commit()
    conn.close()


# ── Decorators ──────────────────────────────────────────────────────────────

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            if request.path in ('/predict', '/batch_predict') or request.is_json:
                return jsonify({'error': 'Please log in to continue.'}), 401
            return redirect(url_for('auth.login', next=request.path))
        return f(*args, **kwargs)
    return decorated


def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('auth.login'))
        if session.get('user_id') != 1:
            flash('Admin access only.', 'error')
            return redirect(url_for('dashboard'))
        return f(*args, **kwargs)
    return decorated


# ── Routes ──────────────────────────────────────────────────────────────────

@auth_bp.route('/register', methods=['GET', 'POST'])
def register():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))

    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        email    = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        confirm  = request.form.get('confirm_password', '')

        error = None
        if not username or not email or not password:
            error = 'All fields are required.'
        elif len(username) < 3:
            error = 'Username must be at least 3 characters.'
        elif len(password) < 6:
            error = 'Password must be at least 6 characters.'
        elif password != confirm:
            error = 'Passwords do not match.'

        if error is None:
            conn = get_db_connection()
            try:
                conn.execute(
                    'INSERT INTO users (username, email, password_hash, created_at) '
                    'VALUES (?, ?, ?, ?)',
                    (username, email, generate_password_hash(password),
                     datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
                )
                conn.commit()
                flash('Account created successfully. Please log in.', 'success')
                return redirect(url_for('auth.login'))
            except sqlite3.IntegrityError:
                error = 'That username or email is already registered.'
            finally:
                conn.close()

        flash(error, 'error')

    return render_template('register.html')


@auth_bp.route('/login', methods=['GET', 'POST'])
def login():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))

    next_page = request.args.get('next', '')

    if request.method == 'POST':
        identifier = request.form.get('username', '').strip()
        password   = request.form.get('password', '')
        next_page  = request.form.get('next', next_page)

        conn = get_db_connection()
        user = conn.execute(
            'SELECT * FROM users WHERE username = ? OR email = ?',
            (identifier, identifier.lower())
        ).fetchone()

        if user and check_password_hash(user['password_hash'], password):
            conn.execute(
                'UPDATE users SET last_login = ? WHERE id = ?',
                (datetime.now().strftime('%Y-%m-%d %H:%M:%S'), user['id'])
            )
            conn.commit()
            conn.close()

            session.clear()
            session['user_id']  = user['id']
            session['username'] = user['username']
            session['is_admin'] = (user['id'] == 1)

            return redirect(next_page if (next_page and next_page.startswith('/')) else url_for('dashboard'))

        conn.close()
        flash('Invalid username / email or password.', 'error')

    return render_template('login.html', next=next_page)


@auth_bp.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'success')
    return redirect(url_for('auth.login'))


# ── Forgot / Reset password ─────────────────────────────────────────────────

@auth_bp.route('/forgot-password', methods=['GET', 'POST'])
def forgot_password():
    """Step 1 – ask for email to find the account."""
    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        conn  = get_db_connection()
        user  = conn.execute('SELECT * FROM users WHERE email = ?', (email,)).fetchone()
        conn.close()

        if user:
            # Store the user id in session so the reset form knows which account
            session['reset_user_id'] = user['id']
            return redirect(url_for('auth.reset_password'))
        flash('No account found with that email address.', 'error')

    return render_template('forgot_password.html')


@auth_bp.route('/reset-password', methods=['GET', 'POST'])
def reset_password():
    """Step 2 – set a new password (only reachable after forgot_password)."""
    if 'reset_user_id' not in session:
        flash('Please start the password reset from the beginning.', 'error')
        return redirect(url_for('auth.forgot_password'))

    if request.method == 'POST':
        password = request.form.get('password', '')
        confirm  = request.form.get('confirm_password', '')

        if len(password) < 6:
            flash('Password must be at least 6 characters.', 'error')
        elif password != confirm:
            flash('Passwords do not match.', 'error')
        else:
            conn = get_db_connection()
            conn.execute(
                'UPDATE users SET password_hash = ? WHERE id = ?',
                (generate_password_hash(password), session['reset_user_id'])
            )
            conn.commit()
            conn.close()
            session.pop('reset_user_id', None)
            flash('Password reset successfully. Please log in.', 'success')
            return redirect(url_for('auth.login'))

    return render_template('reset_password.html')


# ── Admin dashboard ─────────────────────────────────────────────────────────

@auth_bp.route('/admin')
@admin_required
def admin():
    conn  = get_db_connection()
    users = conn.execute(
        'SELECT id, username, email, created_at, last_login FROM users ORDER BY id'
    ).fetchall()
    conn.close()
    return render_template('admin.html', users=users)


@auth_bp.route('/admin/delete/<int:user_id>', methods=['POST'])
@admin_required
def admin_delete_user(user_id):
    if user_id == 1:
        flash('Cannot delete the admin account.', 'error')
        return redirect(url_for('auth.admin'))
    conn = get_db_connection()
    conn.execute('DELETE FROM users WHERE id = ?', (user_id,))
    conn.commit()
    conn.close()
    flash('User deleted.', 'success')
    return redirect(url_for('auth.admin'))
