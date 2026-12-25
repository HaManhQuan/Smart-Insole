"""
families.py — Nhóm gia đình: người nhà đo hộ, người thân ở xa xem và sửa
========================================================================
POST   /api/v1/families                          ← tạo nhóm (người tạo là chủ nhóm)
POST   /api/v1/families/join                     ← tham gia bằng mã mời 6 số
GET    /api/v1/families/me                       ← nhóm của tôi + thành viên
POST   /api/v1/families/me/invite-code           ← tạo mã mời mới (chủ nhóm)
DELETE /api/v1/families/me/members/{user_id}     ← xoá thành viên (chủ nhóm) / tự rời nhóm
GET    /api/v1/families/me/patients              ← hồ sơ người được đo của nhóm
POST   /api/v1/families/me/patients              ← thêm hồ sơ
PATCH  /api/v1/families/me/patients/{id}         ← sửa hồ sơ
DELETE /api/v1/families/me/patients/{id}         ← xoá hẳn hồ sơ và các lần đo (chủ nhóm)
POST   /api/v1/families/me/patients/attach       ← đưa hồ sơ cũ trên điện thoại vào nhóm
GET    /api/v1/families/me/patients/{id}/sessions ← lịch sử đo của một hồ sơ

Tất cả cần header Authorization: Bearer <token> (xem auth.py).
"""

import logging

from fastapi import APIRouter, BackgroundTasks, Depends, Query, Request, status
from sqlalchemy.orm import Session

from app.models.schemas import (
    ErrorResponse, FamilyAttach, FamilyCreate, FamilyJoin, FamilyPatientUpdate, FamilyResponse,
    PatientCreate, PatientResponse, SessionResponse,
)
from app.routers.auth import client_ip, current_user, raise_http
from app.routers.sessions import session_response
from app.services import family_service as fs
from app.services.db_service import PatientORM, UserORM, get_db, get_influx, list_sessions_by_patient

log = logging.getLogger(__name__)
router = APIRouter(prefix="/families", tags=["families"],
                   responses={401: {"model": ErrorResponse}, 404: {"model": ErrorResponse}})


def _member(user: UserORM, db: Session):
    try:
        return fs.require_membership(db, user)
    except fs.FamilyError as e:
        raise_http(e)


@router.post("", response_model=FamilyResponse, status_code=status.HTTP_201_CREATED, summary="Tạo nhóm gia đình",
             responses={409: {"model": ErrorResponse}})
def create_family(body: FamilyCreate, user: UserORM = Depends(current_user), db: Session = Depends(get_db)):
    try:
        m = fs.create_family(db, user, body.name)
    except fs.FamilyError as e:
        raise_http(e)
    return fs.family_view(m, user)


@router.post("/join", response_model=FamilyResponse, summary="Tham gia nhóm bằng mã mời",
             responses={409: {"model": ErrorResponse}, 429: {"model": ErrorResponse}})
def join_family(body: FamilyJoin, request: Request, user: UserORM = Depends(current_user), db: Session = Depends(get_db)):
    try:
        m = fs.join_family(db, user, body.code, client_ip(request))
    except fs.FamilyError as e:
        raise_http(e)
    return fs.family_view(m, user)


@router.get("/me", response_model=FamilyResponse, summary="Nhóm của tôi")
def my_family(user: UserORM = Depends(current_user), db: Session = Depends(get_db)):
    return fs.family_view(_member(user, db), user)


@router.post("/me/invite-code", response_model=FamilyResponse, summary="Tạo mã mời mới (chủ nhóm)",
             responses={403: {"model": ErrorResponse}})
def new_invite_code(user: UserORM = Depends(current_user), db: Session = Depends(get_db)):
    m = _member(user, db)
    try:
        fs.regenerate_code(db, m)
    except fs.FamilyError as e:
        raise_http(e)
    return fs.family_view(m, user)


@router.delete("/me/members/{user_id}", status_code=status.HTTP_204_NO_CONTENT,
               summary="Xoá thành viên (chủ nhóm) hoặc tự rời nhóm",
               responses={403: {"model": ErrorResponse}, 409: {"model": ErrorResponse}})
def remove_member(user_id: int, user: UserORM = Depends(current_user), db: Session = Depends(get_db)):
    m = _member(user, db)
    try:
        fs.remove_member(db, m, user_id)
    except fs.FamilyError as e:
        raise_http(e)


@router.get("/me/patients", response_model=list[PatientResponse], summary="Hồ sơ người được đo của nhóm")
def list_family_patients(user: UserORM = Depends(current_user), db: Session = Depends(get_db)):
    return fs.family_patients(db, _member(user, db).family_id)


@router.post("/me/patients", response_model=PatientResponse, status_code=status.HTTP_201_CREATED,
             summary="Thêm hồ sơ người được đo")
def create_family_patient(body: PatientCreate, user: UserORM = Depends(current_user),
                          db: Session = Depends(get_db)):
    m = _member(user, db)
    p = PatientORM(**body.model_dump(), family_id=m.family_id)
    db.add(p); db.commit(); db.refresh(p)
    return p


@router.post("/me/patients/attach", response_model=list[PatientResponse],
             summary="Đưa hồ sơ đã tạo trên điện thoại vào nhóm")
def attach_family_patients(body: FamilyAttach, user: UserORM = Depends(current_user),
                           db: Session = Depends(get_db)):
    return fs.attach_patients(db, _member(user, db).family_id, body.patients)


@router.patch("/me/patients/{patient_id}", response_model=PatientResponse, summary="Sửa hồ sơ")
def update_family_patient(patient_id: int, body: FamilyPatientUpdate, user: UserORM = Depends(current_user),
                          db: Session = Depends(get_db)):
    m = _member(user, db)
    try:
        p = fs.family_patient(db, m.family_id, patient_id)
    except fs.FamilyError as e:
        raise_http(e)
    for k, v in body.model_dump(exclude_unset=True).items():
        if v is not None or k == "notes":
            setattr(p, k, v)
    db.commit(); db.refresh(p)
    return p


def _delete_signals(session_ids: list[int]) -> None:
    for sid in session_ids:
        try:
            get_influx().delete_session(sid)
        except Exception as e:  # noqa: BLE001
            log.warning("Chưa xoá được tín hiệu session=%d trong InfluxDB: %s", sid, e)


@router.delete("/me/patients/{patient_id}", status_code=status.HTTP_204_NO_CONTENT,
               summary="Xoá hẳn hồ sơ và các lần đo (chủ nhóm)", responses={403: {"model": ErrorResponse}})
def delete_family_patient(patient_id: int, tasks: BackgroundTasks, user: UserORM = Depends(current_user),
                          db: Session = Depends(get_db)):
    m = _member(user, db)
    try:
        ids = fs.delete_patient(db, m, patient_id)
    except fs.FamilyError as e:
        raise_http(e)
    tasks.add_task(_delete_signals, ids)


@router.get("/me/patients/{patient_id}/sessions", response_model=list[SessionResponse],
            summary="Lịch sử đo của một hồ sơ")
def family_patient_sessions(patient_id: int, limit: int = Query(default=30, ge=1, le=100),
                            user: UserORM = Depends(current_user), db: Session = Depends(get_db)):
    m = _member(user, db)
    try:
        fs.family_patient(db, m.family_id, patient_id)
    except fs.FamilyError as e:
        raise_http(e)
    return [session_response(s) for s in list_sessions_by_patient(db, patient_id=patient_id, limit=limit)]
