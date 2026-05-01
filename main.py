from dotenv import load_dotenv
load_dotenv()  # must run before any imports that read env vars

from logging_setup import configure_logging
configure_logging()

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from llm import get_llm
from graph.builder import build_graph
from routes.chat import router
from routes.config import router as config_router
from session import SessionConfig


@asynccontextmanager
async def lifespan(app: FastAPI):
    llm = get_llm()
    app.state.default_llm = llm
    app.state.sessions: dict[str, SessionConfig] = {}
    app.state.graph = build_graph()
    yield


app = FastAPI(title="WebOrchestrator", lifespan=lifespan)
app.include_router(router)
app.include_router(config_router)
app.mount("/", StaticFiles(directory="static", html=True), name="static")
