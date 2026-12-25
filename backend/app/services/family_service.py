"""
family_service.py — Tài khoản và nhóm gia đình cho app điện thoại
==================================================================
Người nhà đo hộ và người thân ở xa cùng thuộc một nhóm; người được đo (ông bà) chỉ là hồ sơ
bệnh nhân của nhóm, không cần tài khoản.

  * Mật khẩu: scrypt (thư viện chuẩn hashlib), muối ngẫu nhiên 16 byte.
  * Token đăng nhập: chuỗi ngẫu nhiên, chỉ lưu sha256 trong DB, hết hạn sau TOKEN_DAYS ngày.
  * Mã mời: 6 chữ số, duy nhất giữa các nhóm, chủ nhóm tạo lại được.
  * Mỗi tài khoản thuộc tối đa một nhóm; mọi thành viên xem và sửa được hồ sơ của nhóm,
    riêng chủ nhóm tạo lại mã mời, xoá thành viên và xoá hồ sơ.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.services.db_service import (
    AuthTokenORM, FamilyMemberORM, FamilyORM, PatientORM, PredictionORM, ReportORM, SessionORM, UserORM,
)

TOKEN_DAYS = 180
_SCRYPT = dict(n=2 ** 14, r=8, p=1, dklen=32)


class FamilyError(Exception):
    """Lỗi nghiệp vụ → router chuyển thành HTTP status tương ứng."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


class AttemptLimiter:
    """Chặn dò mật khẩu / mã mời: tối đa `limit` lần SAI trong `window` giây cho mỗi khoá (bộ nhớ tiến trình)."""

    def __init__(self, limit: int = 10, window: float = 600.0):
        self.limit, self.window = limit, window
        self._fails: dict[str, list[float]] = {}

    def _recent(self, key: str) -> list[float]:
        now = time.monotonic()
        recent = [t for t in self._fails.get(key, []) if now - t < self.window]
        if recent:
            self._fails[key] = recent
        else:
            self._fails.pop(key, None)
        return recent

    def check(self, key: str) -> None:
        if len(self._recent(key)) >= self.limit:
            raise FamilyError(429, "Nhập sai quá nhiều lần, hãy thử lại sau 10 phút")

    def fail(self, key: str) -> None:
        self._fails.setdefault(key, []).append(time.monotonic())

    def reset(self, key: str) -> None:
        self._fails.pop(key, None)


login_limiter = AttemptLimiter()
join_limiter = AttemptLimiter()


def _commit_or_conflict(db: Session, detail: str) -> None:
    """Hai request đồng thời cùng qua bước kiểm tra trùng → ràng buộc unique của DB chặn, trả 409."""
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise FamilyError(409, detail)


# ---------------------------------------------------------------------------
# Mật khẩu và token
# ---------------------------------------------------------------------------

def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode(), salt=salt, **_SCRYPT)
    return f"scrypt${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, salt_hex, dk_hex = stored.split("$")
    except ValueError:
        return False
    dk = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt_hex), **_SCRYPT)
    return hmac.compare_digest(dk.hex(), dk_hex)


def _sha256(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def issue_token(db: Session, user: UserORM) -> str:
    token = secrets.token_urlsafe(32)
    db.add(AuthTokenORM(user_id=user.id, token_hash=_sha256(token),
                        expires_at=datetime.now(timezone.utc) + timedelta(days=TOKEN_DAYS)))
    db.commit()
    return token


def user_from_token(db: Session, token: str) -> Optional[UserORM]:
    row = db.query(AuthTokenORM).filter(AuthTokenORM.token_hash == _sha256(token)).first()
    if row is None:
        return None
    exp = row.expires_at if row.expires_at.tzinfo else row.expires_at.replace(tzinfo=timezone.utc)  # SQLite bỏ tz
    if exp < datetime.now(timezone.utc):
        db.delete(row); db.commit()
        return None
    return db.get(UserORM, row.user_id)


def revoke_token(db: Session, token: str) -> None:
    db.query(AuthTokenORM).filter(AuthTokenORM.token_hash == _sha256(token)).delete()
    db.commit()


# ---------------------------------------------------------------------------
# Tài khoản
# ---------------------------------------------------------------------------

def register(db: Session, phone: str, display_name: str, password: str) -> UserORM:
    if db.query(UserORM).filter(UserORM.phone == phone).first():
        raise FamilyError(409, "Số điện thoại này đã có tài khoản")
    user = UserORM(phone=phone, display_name=display_name, password_hash=hash_password(password))
    db.add(user)
    _commit_or_conflict(db, "Số điện thoại này đã có tài khoản")
    db.refresh(user)
    return user


def login(db: Session, phone: str, password: str, client: str = "") -> UserORM:
    key = f"{client}|{phone}"
    login_limiter.check(key)
    user = db.query(UserORM).filter(UserORM.phone == phone).first()
    if user is None or not verify_password(password, user.password_hash):
        login_limiter.fail(key)
        raise FamilyError(401, "Sai số điện thoại hoặc mật khẩu")
    login_limiter.reset(key)
    return user


# ---------------------------------------------------------------------------
# Nhóm gia đình
# ---------------------------------------------------------------------------

def membership(db: Session, user: UserORM) -> Optional[FamilyMemberORM]:
    return db.query(FamilyMemberORM).filter(FamilyMemberORM.user_id == user.id).first()


def require_membership(db: Session, user: UserORM) -> FamilyMemberORM:
    m = membership(db, user)
    if m is None:
        raise FamilyError(404, "Bạn chưa thuộc nhóm gia đình nào")
    return m


def _new_code(db: Session) -> str:
    for _ in range(50):
        code = f"{secrets.randbelow(10 ** 6):06d}"
        if not db.query(FamilyORM).filter(FamilyORM.invite_code == code).first():
            return code
    raise FamilyError(503, "Không tạo được mã mời, thử lại sau")


def create_family(db: Session, user: UserORM, name: str) -> FamilyMemberORM:
    if membership(db, user):
        raise FamilyError(409, "Bạn đã thuộc một nhóm gia đình")
    fam = FamilyORM(name=name, invite_code=_new_code(db))
    db.add(fam); db.flush()
    m = FamilyMemberORM(family_id=fam.id, user_id=user.id, role="owner")
    db.add(m)
    _commit_or_conflict(db, "Bạn đã thuộc một nhóm gia đình")
    db.refresh(m)
    return m


def join_family(db: Session, user: UserORM, code: str, client: str = "") -> FamilyMemberORM:
    join_limiter.check(client)
    fam = db.query(FamilyORM).filter(FamilyORM.invite_code == code).first()
    if fam is None:
        join_limiter.fail(client)
        raise FamilyError(404, "Mã mời không đúng")
    m = membership(db, user)
    if m is not None:
        if m.family_id == fam.id:
            return m                                             # nhập lại mã của chính nhóm mình
        raise FamilyError(409, "Bạn đã thuộc một nhóm gia đình khác")
    m = FamilyMemberORM(family_id=fam.id, user_id=user.id, role="member")
    db.add(m)
    _commit_or_conflict(db, "Bạn đã thuộc một nhóm gia đình")
    db.refresh(m)
    return m


def regenerate_code(db: Session, m: FamilyMemberORM) -> FamilyORM:
    if m.role != "owner":
        raise FamilyError(403, "Chỉ chủ nhóm được tạo mã mời mới")
    m.family.invite_code = _new_code(db)
    db.commit(); db.refresh(m.family)
    return m.family


def remove_member(db: Session, m: FamilyMemberORM, user_id: int) -> None:
    """Chủ nhóm xoá người khác; thành viên tự rời nhóm (user_id = chính mình)."""
    target = (db.query(FamilyMemberORM)
              .filter(FamilyMemberORM.family_id == m.family_id, FamilyMemberORM.user_id == user_id).first())
    if target is None:
        raise FamilyError(404, "Không có thành viên này trong nhóm")
    if target.user_id != m.user_id and m.role != "owner":
        raise FamilyError(403, "Chỉ chủ nhóm được xoá thành viên khác")
    if target.role == "owner":
        others = db.query(FamilyMemberORM).filter(FamilyMemberORM.family_id == m.family_id,
                                                  FamilyMemberORM.user_id != target.user_id).count()
        if others:
            raise FamilyError(409, "Chủ nhóm không rời nhóm khi vẫn còn thành viên khác")
        if family_patients(db, m.family_id):                     # tránh hồ sơ không còn ai xem được
            raise FamilyError(409, "Hãy xoá hết hồ sơ của nhóm trước khi rời nhóm")
        db.delete(m.family)                                      # nhóm trống → xoá luôn
    else:
        if target.user_id != m.user_id:
            m.family.invite_code = _new_code(db)                 # người bị xoá không vào lại bằng mã cũ
        db.delete(target)
    db.commit()


def family_view(m: FamilyMemberORM, me: UserORM) -> dict:
    fam = m.family
    return {
        "id": fam.id, "name": fam.name, "invite_code": fam.invite_code, "my_role": m.role,
        "members": [{"user_id": x.user_id, "display_name": x.user.display_name, "phone": x.user.phone,
                     "role": x.role, "is_me": x.user_id == me.id}
                    for x in sorted(fam.members, key=lambda x: (x.role != "owner", x.id))],
    }


# ---------------------------------------------------------------------------
# Hồ sơ người được đo của nhóm
# ---------------------------------------------------------------------------

def family_patients(db: Session, family_id: int) -> list[PatientORM]:
    return db.query(PatientORM).filter(PatientORM.family_id == family_id).order_by(PatientORM.id).all()


def family_patient(db: Session, family_id: int, patient_id: int) -> PatientORM:
    p = db.get(PatientORM, patient_id)
    if p is None or p.family_id != family_id:
        raise FamilyError(404, f"Không có hồ sơ id={patient_id} trong nhóm")
    return p


def attach_patients(db: Session, family_id: int, items: list) -> list[PatientORM]:
    """
    Đưa hồ sơ đã tạo trên điện thoại (trước khi có nhóm) vào nhóm. Phải khớp cả tên và năm sinh:
    chỉ biết id thì không nhận được hồ sơ của người khác. Hồ sơ không khớp / của nhóm khác: bỏ qua.
    """
    out = {}
    for it in items:
        p = db.get(PatientORM, it.id)
        if (p is None or p.family_id not in (None, family_id)
                or p.full_name != it.full_name or p.birth_year != it.birth_year):
            continue
        p.family_id = family_id
        out[p.id] = p
    db.commit()
    return list(out.values())


def delete_patient(db: Session, m: FamilyMemberORM, patient_id: int) -> list[int]:
    """Xoá hẳn hồ sơ và mọi lần đo (chỉ chủ nhóm). Trả id các phiên để router xoá tín hiệu trong InfluxDB."""
    if m.role != "owner":
        raise FamilyError(403, "Chỉ chủ nhóm được xoá hồ sơ")
    p = family_patient(db, m.family_id, patient_id)
    ids = [i for (i,) in db.query(SessionORM.id).filter(SessionORM.patient_id == p.id)]
    if ids:
        for orm in (PredictionORM, ReportORM):
            db.query(orm).filter(orm.session_id.in_(ids)).delete(synchronize_session=False)
        db.query(SessionORM).filter(SessionORM.id.in_(ids)).delete(synchronize_session=False)
    db.query(PatientORM).filter(PatientORM.id == p.id).delete(synchronize_session=False)
    db.commit()
    return ids


# ---------------------------------------------------------------------------
# Quyền truy cập ở các API dùng chung với web bác sĩ
# ---------------------------------------------------------------------------

def can_access(patient: PatientORM, family_id: Optional[int]) -> bool:
    """Hồ sơ của nhóm gia đình: chỉ thành viên nhóm đó. Hồ sơ phòng khám (family_id trống): như cũ."""
    return patient.family_id is None or patient.family_id == family_id
