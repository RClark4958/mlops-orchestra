from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import asyncio
import logging
import json


class AgentState(Enum):
    IDLE = "idle"
    WORKING = "working"
    WAITING = "waiting"
    ERROR = "error"
    COMPLETED = "completed"


class MessageType(Enum):
    TASK = "task"
    RESULT = "result"
    ERROR = "error"
    STATUS = "status"
    COORDINATION = "coordination"


@dataclass
class AgentMessage:
    sender: str
    recipient: str
    message_type: MessageType
    content: Dict[str, Any]
    timestamp: datetime = field(default_factory=datetime.now)
    correlation_id: Optional[str] = None
    priority: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sender": self.sender,
            "recipient": self.recipient,
            "message_type": self.message_type.value,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "correlation_id": self.correlation_id,
            "priority": self.priority
        }


class BaseAgent(ABC):
    def __init__(self, name: str, role: str, capabilities: List[str]):
        self.name = name
        self.role = role
        self.capabilities = capabilities
        self.state = AgentState.IDLE
        self.message_queue = asyncio.Queue()
        self.memory: List[AgentMessage] = []
        self.context: Dict[str, Any] = {}
        self.logger = logging.getLogger(f"{self.__class__.__name__}.{name}")
        self.collaborators: Dict[str, 'BaseAgent'] = {}

    @abstractmethod
    async def process_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        pass

    @abstractmethod
    async def validate_task(self, task: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        pass

    async def receive_message(self, message: AgentMessage) -> None:
        self.logger.info(f"Received message from {message.sender}: {message.message_type.value}")
        await self.message_queue.put(message)
        self.memory.append(message)

    async def send_message(self, recipient: str, message_type: MessageType,
                          content: Dict[str, Any], correlation_id: Optional[str] = None) -> None:
        message = AgentMessage(
            sender=self.name,
            recipient=recipient,
            message_type=message_type,
            content=content,
            correlation_id=correlation_id
        )

        if recipient in self.collaborators:
            await self.collaborators[recipient].receive_message(message)
        else:
            self.logger.warning(f"Unknown recipient: {recipient}")

    async def run(self) -> None:
        self.logger.info(f"{self.name} agent started")
        while True:
            try:
                message = await asyncio.wait_for(
                    self.message_queue.get(),
                    timeout=1.0
                )
                await self.handle_message(message)
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                self.logger.error(f"Error processing message: {e}")
                self.state = AgentState.ERROR

    async def handle_message(self, message: AgentMessage) -> None:
        self.state = AgentState.WORKING

        try:
            if message.message_type == MessageType.TASK:
                is_valid, error_msg = await self.validate_task(message.content)
                if is_valid:
                    result = await self.process_task(message.content)
                    await self.send_message(
                        message.sender,
                        MessageType.RESULT,
                        result,
                        message.correlation_id
                    )
                else:
                    await self.send_message(
                        message.sender,
                        MessageType.ERROR,
                        {"error": error_msg},
                        message.correlation_id
                    )
            elif message.message_type == MessageType.STATUS:
                await self.handle_status_request(message)
            elif message.message_type == MessageType.COORDINATION:
                await self.handle_coordination(message)

        except Exception as e:
            self.logger.error(f"Error handling message: {e}")
            await self.send_message(
                message.sender,
                MessageType.ERROR,
                {"error": str(e)},
                message.correlation_id
            )
        finally:
            self.state = AgentState.IDLE

    async def handle_status_request(self, message: AgentMessage) -> None:
        status = {
            "name": self.name,
            "role": self.role,
            "state": self.state.value,
            "capabilities": self.capabilities,
            "queue_size": self.message_queue.qsize()
        }
        await self.send_message(
            message.sender,
            MessageType.STATUS,
            status,
            message.correlation_id
        )

    async def handle_coordination(self, message: AgentMessage) -> None:
        action = message.content.get("action")
        if action == "register_collaborator":
            collaborator = message.content.get("agent")
            if collaborator:
                self.collaborators[collaborator.name] = collaborator
                self.logger.info(f"Registered collaborator: {collaborator.name}")
        elif action == "update_context":
            self.context.update(message.content.get("context", {}))
            self.logger.info(f"Context updated: {self.context}")

    def add_collaborator(self, agent: 'BaseAgent') -> None:
        self.collaborators[agent.name] = agent
        self.logger.info(f"Added collaborator: {agent.name}")

    def get_capabilities(self) -> List[str]:
        return self.capabilities

    def get_state(self) -> AgentState:
        return self.state