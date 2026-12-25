"""
auth.py — Tài khoản người dùng app điện thoại
===============================================
POST /api/v1/auth/register   ← đăng ký (số điện thoại + mật khẩu)
POST /api/v1/auth/login      ← đăng nhập, trả token
POST /api/v1/auth/logout     ← huỷ token hiện tại
GET  /api/v1/auth/me         ← tài khoản + nhóm gia đình (nếu có)

Các API khác của app gửi header  Authorization: Bearer <token>.
"""

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from sqlalchemy.orm import Session

from app.models.schemas import AuthResponse, ErrorResponse, MeResponse, UserLogin, UserRegister
from app.services import family_service as fs
from app.services.db_service import UserORM, get_db

router = APIRouter(prefix="/auth", tags=["auth"])


def _bearer(authorization: str | None) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Chưa đăng nhập")
    return authorization[7:].strip()


def current_user(authorization: str | None = Header(default=None), db: Session = Depends(get_db)) -> UserORM:
    user = fs.user_from_token(db, _bearer(authorization))
    if user is None:
        raise HTTPException(status_code=401, detail="Phiên đăng nhập đã hết hạn, hãy đăng nhập lại")
    return user


def family_scope(authorization: str | None = Header(default=None), db: Session = Depends(get_db)) -> int | None:
    """
    Nhóm của người gọi, cho các API dùng chung với web bác sĩ (không đăng nhập → None).
    Token gửi lên mà sai / hết hạn → 401 để app hỏi đăng nhập lại.
    """
    if authorization is None:
        return None
    m = fs.membership(db, current_user(authorization, db))
    return m.family_id if m else None


def client_ip(request: Request) -> str:
    return request.client.host if request.client else ""


def raise_http(e: fs.FamilyError):
    raise HTTPException(status_code=e.status, detail=e.detail)


@router.post("/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED,
             summary="Đăng ký tài khoản", responses={409: {"model": ErrorResponse}})
def register(body: UserRegister, db: Session = Depends(get_db)):
    try:
        user = fs.register(db, body.phone, body.display_name, body.password)
    except fs.FamilyError as e:
        raise_http(e)
    return AuthResponse(token=fs.issue_token(db, user), user=user)


@router.post("/login", response_model=AuthResponse, summary="Đăng nhập",
             responses={401: {"model": ErrorResponse}, 429: {"model": ErrorResponse}})
def login(body: UserLogin, request: Request, db: Session = Depends(get_db)):
    try:
        user = fs.login(db, body.phone, body.password, client_ip(request))
    except fs.FamilyError as e:
        raise_http(e)
    return AuthResponse(token=fs.issue_token(db, user), user=user)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT, summary="Đăng xuất")
def logout(authorization: str | None = Header(default=None), db: Session = Depends(get_db)):
    fs.revoke_token(db, _bearer(authorization))


@router.get("/me", response_model=MeResponse, summary="Tài khoản hiện tại và nhóm gia đình",
            responses={401: {"model": ErrorResponse}})
def me(user: UserORM = Depends(current_user), db: Session = Depends(get_db)):
    m = fs.membership(db, user)
    return MeResponse(user=user, family=fs.family_view(m, user) if m else None)
