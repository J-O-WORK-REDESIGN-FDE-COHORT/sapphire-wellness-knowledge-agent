"""Main entry point for the Sapphire Wellness Knowledge A2A server."""

import logging
import os
import sys

import click
import httpx
import uvicorn
from a2a.server.apps import A2AStarletteApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import (
    BasePushNotificationSender,
    InMemoryPushNotificationConfigStore,
    InMemoryTaskStore,
)
from a2a.types import AgentCapabilities, AgentCard, AgentSkill
from dotenv import load_dotenv
from phoenix.otel import register

from agent import KnowledgeAgent
from agent_executor import KnowledgeAgentExecutor

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MissingConfigError(Exception):
    """Exception for missing configuration."""


@click.command()
@click.option("--host", "host", default="localhost")
@click.option("--port", "port", default=10001)
def main(host: str, port: int):
    """Start the Sapphire Wellness Knowledge Agent A2A server."""
    try:
        openai_api_key = os.getenv("OPENAI_API_KEY")
        openai_model = os.getenv("OPENAI_MODEL")
        if not openai_api_key:
            raise MissingConfigError("OPENAI_API_KEY environment variable not set.")
        if not openai_model:
            raise MissingConfigError("OPENAI_MODEL environment variable not set.")

        phoenix_endpoint = os.getenv(
            "PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:6006/v1/traces"
        )
        register(
            project_name="sapphire-wellness-knowledge-agent",
            endpoint=phoenix_endpoint,
            auto_instrument=True,
        )

        capabilities = AgentCapabilities(streaming=True, push_notifications=True)
        skill = AgentSkill(
            id="wellness_knowledge_qa",
            name="Wellness Knowledge Q&A",
            description=(
                "Answers wellness questions using grounded retrieval from indexed "
                "wellness documents."
            ),
            tags=["rag", "wellness", "knowledge", "semantic-search", "a2a"],
            examples=[
                "What are practical ways to improve sleep quality?",
                "How can beginners safely start a walking plan?",
                "What are risk factors and prevention tips for high blood pressure?",
            ],
        )
        agent_card = AgentCard(
            name="Sapphire Wellness Knowledge Agent",
            description=(
                "An agentic RAG A2A server for grounded wellness question answering."
            ),
            url=f"http://{host}:{port}/",
            version="2.0.0",
            default_input_modes=KnowledgeAgent.SUPPORTED_CONTENT_TYPES,
            default_output_modes=KnowledgeAgent.SUPPORTED_CONTENT_TYPES,
            capabilities=capabilities,
            skills=[skill],
        )

        httpx_client = httpx.AsyncClient()
        push_config_store = InMemoryPushNotificationConfigStore()
        push_sender = BasePushNotificationSender(
            httpx_client=httpx_client, config_store=push_config_store
        )
        request_handler = DefaultRequestHandler(
            agent_executor=KnowledgeAgentExecutor(),
            task_store=InMemoryTaskStore(),
            push_config_store=push_config_store,
            push_sender=push_sender,
        )
        server = A2AStarletteApplication(
            agent_card=agent_card, http_handler=request_handler
        )

        logger.info("Starting Sapphire Wellness Knowledge Agent on %s:%s", host, port)
        uvicorn.run(server.build(), host=host, port=port)
    except MissingConfigError as exc:
        logger.error("Configuration Error: %s", exc)
        sys.exit(1)
    except Exception as exc:  # pragma: no cover - runtime safety
        logger.error("An error occurred during server startup: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
