"""Ponto de entrada: a Vercel (e o uvicorn local) procuram a variável `app` aqui."""

from spotai_api.app import create_app

app = create_app()
