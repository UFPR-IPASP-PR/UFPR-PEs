import argparse
import json
import re
import secrets
import sys
from datetime import datetime

from auth import USERS_FILE, hash_password, write_private_json

NAME_RE = re.compile(r"^[a-z0-9_]{2,16}$")
PASSWORD_ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"
PASSWORD_LENGTH = 12


def read_users():
    if not USERS_FILE.is_file():
        return {}
    return json.loads(USERS_FILE.read_text(encoding="utf-8"))


def now():
    return datetime.now().isoformat(timespec="seconds")


def new_password():
    return "".join(secrets.choice(PASSWORD_ALPHABET) for _ in range(PASSWORD_LENGTH))


def normalize(name):
    name = name.strip().lower()
    if not NAME_RE.match(name):
        sys.exit(f"invalid name '{name}': use 2-16 chars from a-z, 0-9, _")
    return name


def cmd_add(users, names):
    issued = []
    for name in names:
        if name in users:
            sys.exit(f"'{name}' already exists, use reset to change the password")
    for name in names:
        password = new_password()
        users[name] = {"hash": hash_password(password), "active": True, "created_at": now()}
        issued.append((name, password))
    write_private_json(USERS_FILE, users)
    for name, password in issued:
        print(f"{name}\t{password}")


def cmd_reset(users, names):
    issued = []
    for name in names:
        if name not in users:
            sys.exit(f"'{name}' not found")
    for name in names:
        password = new_password()
        users[name]["hash"] = hash_password(password)
        users[name]["active"] = True
        users[name]["reset_at"] = now()
        issued.append((name, password))
    write_private_json(USERS_FILE, users)
    for name, password in issued:
        print(f"{name}\t{password}")


def cmd_set_active(users, names, active):
    for name in names:
        if name not in users:
            sys.exit(f"'{name}' not found")
    for name in names:
        users[name]["active"] = active
    write_private_json(USERS_FILE, users)
    print(f"{'enabled' if active else 'disabled'}: {', '.join(names)}")


def cmd_list(users):
    if not users:
        print("no users")
        return
    for name in sorted(users):
        u = users[name]
        status = "active" if u.get("active") else "disabled"
        print(f"{name}\t{status}\t{u.get('created_at', '')}")


def main():
    parser = argparse.ArgumentParser(description="Manage frame_validator annotators")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for cmd in ("add", "reset", "disable", "enable"):
        p = sub.add_parser(cmd)
        p.add_argument("names", nargs="+")
    sub.add_parser("list")
    args = parser.parse_args()

    users = read_users()
    if args.cmd == "list":
        cmd_list(users)
        return
    names = list(dict.fromkeys(normalize(n) for n in args.names))
    if args.cmd == "add":
        cmd_add(users, names)
    elif args.cmd == "reset":
        cmd_reset(users, names)
    elif args.cmd == "disable":
        cmd_set_active(users, names, False)
    elif args.cmd == "enable":
        cmd_set_active(users, names, True)


if __name__ == "__main__":
    main()