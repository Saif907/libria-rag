"""
graph_schema.py
Locked entity/relation schema for GraphRAG extraction.
Import KnowledgeGraph, Node, Edge into your extractor.
"""

from enum import Enum
from typing import List
from pydantic import BaseModel, Field


class EntityType(str, Enum):
    PRACTICE = "Practice"      # actionable technique/habit
    CONCEPT = "Concept"        # named idea/framework
    OUTCOME = "Outcome"        # result/benefit/harm
    CONDITION = "Condition"    # precondition/context needed for something to work
    CLAIM = "Claim"            # an assertion the author makes


class RelationType(str, Enum):
    CAUSES = "causes"
    PREVENTS = "prevents"
    REQUIRES = "requires"
    PREREQUISITE_OF = "prerequisite_of"
    APPLIED_TO = "applied_to"
    CONTRADICTS = "contradicts"   # for cross-book conflicting claims


class Node(BaseModel):
    id: str = Field(..., description="Short unique id within this chunk, e.g. 'n1'")
    name: str = Field(..., description="Canonical short name of the entity")
    type: EntityType


class Edge(BaseModel):
    source: str = Field(..., description="id of the source node")
    relationship: RelationType
    target: str = Field(..., description="id of the target node")
    context: str = Field(..., description="Short evidence/quote from text, under 15 words")


class KnowledgeGraph(BaseModel):
    nodes: List[Node] = Field(default_factory=list)
    edges: List[Edge] = Field(default_factory=list)


def strict_json_schema() -> dict:
    """
    Returns KnowledgeGraph's JSON schema with additionalProperties:false
    and full 'required' lists injected everywhere, required for
    Groq/OpenAI strict json_schema mode (which needs every property
    listed as required, even ones with defaults).
    """
    schema = KnowledgeGraph.model_json_schema()

    def lock(node):
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"].keys())
            for v in node.values():
                lock(v)
        elif isinstance(node, list):
            for item in node:
                lock(item)

    lock(schema)
    return schema