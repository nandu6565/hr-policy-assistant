"""Query classification: label each message (policy, greeting, meta, clarify, escalate) before retrieval."""
from app.classification.classifier import classify_query   # the rule-based classifier
from app.classification.schemas import Classification, QueryType   # result type and labels

__all__ = ["classify_query", "Classification", "QueryType"]