"""Проверка конфигурации требует только Docker CLI, не запущенный Engine."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts.common import compose_quote
from scripts.local import compose_command


@pytest.mark.skipif(not shutil.which("docker"), reason="Docker CLI не установлен")
def test_local_and_cloud_compose_ports_credentials_and_healthchecks(tmp_path):
    # Arrange
    root = Path(__file__).resolve().parents[1]
    password = "p$a#s's\\\\tail"
    env_file = tmp_path / ".env"
    env_file.write_text(
        "BOT_TOKEN=test\nPOSTGRES_PORT=55432\nPOSTGRES_PASSWORD=" + compose_quote(password) + "\n",
        encoding="utf-8",
    )
    environ = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("POSTGRES_", "BOT_TOKEN", "COMPOSE_"))
    }
    command = compose_command(root)
    command[command.index("--env-file") + 1] = str(env_file)

    def config(command):
        result = subprocess.run(
            [*command, "config", "--format", "json"],
            env=environ,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )
        assert result.returncode == 0, "Docker Compose не смог разобрать конфигурацию"
        return json.loads(result.stdout)["services"]

    # Act
    local = config(command)
    cloud = config(
        [
            "docker",
            "compose",
            "--env-file",
            str(env_file),
            "-f",
            str(root / "compose.yaml"),
            "--profile",
            "cloud",
        ]
    )
    # Assert
    assert local["db"]["ports"][0]["host_ip"] == "127.0.0.1"
    assert local["db"]["ports"][0]["published"] == "55432"
    # config экранирует доллар для повторного чтения сохранённого Compose YAML/JSON.
    assert local["db"]["environment"]["POSTGRES_PASSWORD"].replace("$$", "$") == password
    assert all(not service.get("ports") for service in cloud.values())
    assert cloud["bot"]["environment"]["POSTGRES_HOST"] == "db"
    assert cloud["bot"]["environment"]["POSTGRES_PORT"] == "5432"
    assert "app.healthcheck" in cloud["bot"]["healthcheck"]["test"]
    assert cloud["bot"]["healthcheck"]["timeout"] == "20s"
    assert cloud["bot"]["depends_on"]["db"]["condition"] == "service_healthy"


@pytest.mark.skipif(not shutil.which("docker"), reason="Docker CLI не установлен")
def test_llm_settings_from_env_file_reach_the_bot_container(tmp_path):
    # Arrange
    root = Path(__file__).resolve().parents[1]
    env_file = tmp_path / ".env"
    env_file.write_text(
        "BOT_TOKEN=test\nPOSTGRES_PASSWORD=db\n"
        "LLM_BASE_URL=https://llm.example/v1\nLLM_MODEL=test-model\nLLM_API_KEY=sk-test\n"
        "HISTORY_MAX_MESSAGES=7\n"
        "SCHEDULE_TIMEZONE=Asia/Tbilisi\n"
        "WEATHER_PROXY_URL=socks5://proxy.example:1080\n",
        encoding="utf-8",
    )
    environ = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(
            (
                "POSTGRES_",
                "BOT_TOKEN",
                "COMPOSE_",
                "LLM_",
                "HISTORY_",
                "SCHEDULE_",
                "MATERIALS_",
                "WEATHER_",
                "MCP_",
            )
        )
    }
    # Act
    result = subprocess.run(
        [
            "docker",
            "compose",
            "--env-file",
            str(env_file),
            "-f",
            str(root / "compose.yaml"),
            "--profile",
            "cloud",
            "config",
            "--format",
            "json",
        ],
        env=environ,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    # Assert
    assert result.returncode == 0, "Docker Compose не смог разобрать конфигурацию"
    bot_env = json.loads(result.stdout)["services"]["bot"]["environment"]
    assert bot_env["LLM_BASE_URL"] == "https://llm.example/v1"
    assert bot_env["LLM_MODEL"] == "test-model"
    assert bot_env["LLM_API_KEY"] == "sk-test"
    assert bot_env["HISTORY_MAX_MESSAGES"] == "7"
    assert bot_env["LLM_TIMEOUT_SECONDS"] == "30"
    assert bot_env["SCHEDULE_TIMEZONE"] == "Asia/Tbilisi"
    assert bot_env["WEATHER_PROXY_URL"] == "socks5://proxy.example:1080"
    assert bot_env["SCHEDULE_FILE"] == "data/schedule.json"
    assert bot_env["MATERIALS_DIR"] == "data/materials"
    assert bot_env["MCP_OWNER_SECRET"] == ""
