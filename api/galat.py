"""Bentuk galat seragam (docs/kontrak_api.md, bagian 5):
{"error": {"status": 413, "kode": "BERKAS_TERLALU_BESAR", "pesan": "...", "detail": {}}}
"""
from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError
from starlette.exceptions import HTTPException as StarletteHTTPException

log = logging.getLogger("notulen.api")


class GalatAPI(Exception):
    def __init__(self, status: int, kode: str, pesan: str, detail: dict | None = None):
        super().__init__(pesan)
        self.status, self.kode, self.pesan, self.detail = status, kode, pesan, detail or {}

    def isi(self) -> dict:
        return {"status": self.status, "kode": self.kode, "pesan": self.pesan, "detail": self.detail}


def respons_galat(g: GalatAPI) -> JSONResponse:
    return JSONResponse({"error": g.isi()}, status_code=g.status)


def db_tidak_tersedia() -> GalatAPI:
    return GalatAPI(503, "DATABASE_TIDAK_TERSEDIA",
                    "Database tidak bisa dihubungi. Coba lagi sebentar lagi atau hubungi pengelola.")


def _dari_validasi(exc: RequestValidationError) -> GalatAPI:
    e = exc.errors()[0] if exc.errors() else {}
    lokasi = [str(x) for x in e.get("loc", []) if x not in ("query", "path", "body", "form")]
    return GalatAPI(422, "VALIDASI_GAGAL", "Isian tidak valid.",
                    {"field": ".".join(lokasi) or None, "nilai": e.get("input"), "alasan": e.get("msg")})


def pasang_penangan(app: FastAPI) -> None:
    @app.exception_handler(GalatAPI)
    async def _galat(_: Request, exc: GalatAPI):
        return respons_galat(exc)

    @app.exception_handler(RequestValidationError)
    async def _validasi(_: Request, exc: RequestValidationError):
        return respons_galat(_dari_validasi(exc))

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException):
        kode = {404: "TIDAK_DITEMUKAN", 405: "METODE_TIDAK_DIIZINKAN"}.get(exc.status_code, "KESALAHAN_HTTP")
        pesan = {404: "Alamat tidak ada.", 405: "Metode tidak diizinkan untuk alamat ini."}.get(exc.status_code,
                                                                                            str(exc.detail))
        return respons_galat(GalatAPI(exc.status_code, kode, pesan))

    @app.exception_handler(ServerSelectionTimeoutError)
    @app.exception_handler(ConnectionFailure)
    async def _db(_: Request, exc: Exception):
        return respons_galat(db_tidak_tersedia())

    @app.exception_handler(Exception)
    async def _lain(request: Request, exc: Exception):
        log.exception("kesalahan tak terduga di %s %s", request.method, request.url.path)
        return respons_galat(GalatAPI(500, "KESALAHAN_SERVER", "Terjadi kesalahan di server.",
                                      {"jenis": type(exc).__name__}))
