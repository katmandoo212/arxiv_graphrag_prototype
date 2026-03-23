"""
Neo4j query functions for the admin dashboard.

Provides optimized Cypher queries for dashboard statistics and monitoring.
"""

import os
from neo4j import GraphDatabase
from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
import yaml


class DashboardQueries:
    """Query handler for dashboard data from Neo4j."""

    def __init__(self, config_path: str = "config/settings.yaml"):
        """Initialize Neo4j driver with settings from config file or environment variables.

        Credentials are loaded from (in order of precedence):
        1. Environment variables: NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, NEO4J_DATABASE
        2. Configuration file (config/settings.yaml)
        3. Default values (not recommended for production)
        """
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        neo4j_config = config.get("neo4j", {})

        # Use environment variables with fallback to config file
        uri = os.environ.get("NEO4J_URI", neo4j_config.get("uri", "bolt://localhost:7687"))
        username = os.environ.get("NEO4J_USERNAME", neo4j_config.get("username", "neo4j"))
        password = os.environ.get("NEO4J_PASSWORD", neo4j_config.get("password", ""))
        database = os.environ.get("NEO4J_DATABASE", neo4j_config.get("database", "neo4j"))

        if not password:
            raise ValueError(
                "Neo4j password not set. Set NEO4J_PASSWORD environment variable "
                "or configure password in config/settings.yaml"
            )

        self.driver = GraphDatabase.driver(
            uri,
            auth=(username, password),
            database=database
        )

    def close(self):
        """Close the Neo4j driver."""
        self.driver.close()

    # ============ Overview Tab Queries ============

    def get_paper_counts(self) -> Dict[str, Any]:
        """Get total paper count and breakdown by category.

        Returns:
            Dictionary with 'success', 'error', and 'data' keys
        """
        try:
            with self.driver.session() as session:
                # Combined query for both total and category breakdown
                result = session.run("""
                    MATCH (p:Paper)
                    WITH count(p) as total, collect(p.primary_category) as categories
                    UNWIND categories as cat
                    WITH total, cat
                    RETURN total as total_papers,
                           collect({category: cat, count: 1}) as category_data
                """).single()

                if not result:
                    return {"success": True, "error": None, "data": {"total": 0, "by_category": []}}

                # Get category counts in separate query (more reliable)
                category_result = session.run("""
                    MATCH (p:Paper)
                    RETURN p.primary_category as category, count(p) as count
                    ORDER BY count DESC
                """).data()

                return {
                    "success": True,
                    "error": None,
                    "data": {
                        "total": result["total_papers"] if result else 0,
                        "by_category": category_result
                    }
                }

        except Exception as e:
            return {"success": False, "error": str(e), "data": {"total": 0, "by_category": []}}

    def get_citation_stats(self) -> Dict[str, Any]:
        """Get citation statistics.

        Returns:
            Dictionary with 'success', 'error', and 'data' keys
        """
        try:
            with self.driver.session() as session:
                # Combined query for all citation stats
                result = session.run("""
                    MATCH (p:Paper)
                    WITH count(p) as total_papers,
                         count { (p)<-[:CITES]-() } as citations
                    WITH total_papers,
                         sum(citations) as total_citations,
                         max(citations) as max_citations,
                         avg(citations) as avg_citations,
                         sum(CASE WHEN citations = 0 THEN 1 ELSE 0 END) as zero_citations
                    RETURN total_papers, total_citations, max_citations,
                           round(avg_citations, 2) as avg_citations, zero_citations
                """).single()

                if not result:
                    return {"success": True, "error": None, "data": {
                        "total": 0, "max": 0, "avg": 0, "zero_citations": 0
                    }}

                return {
                    "success": True,
                    "error": None,
                    "data": {
                        "total": result["total_citations"] or 0,
                        "max": result["max_citations"] or 0,
                        "avg": result["avg_citations"] or 0,
                        "zero_citations": result["zero_citations"] or 0
                    }
                }

        except Exception as e:
            return {"success": False, "error": str(e), "data": {"total": 0, "max": 0, "avg": 0, "zero_citations": 0}}

    def get_entity_counts(self) -> Dict[str, Any]:
        """Get entity extraction statistics.

        Returns:
            Dictionary with 'success', 'error', and 'data' keys
        """
        try:
            with self.driver.session() as session:
                result = session.run("""
                    MATCH (e:Entity)
                    RETURN e.type as type, count(e) as count
                    ORDER BY count DESC
                """).data()

                entity_dict = {row["type"]: row["count"] for row in result}
                return {
                    "success": True,
                    "error": None,
                    "data": {
                        "methods": entity_dict.get("methods", 0),
                        "datasets": entity_dict.get("datasets", 0),
                        "metrics": entity_dict.get("metrics", 0),
                        "concepts": entity_dict.get("concepts", 0),
                        "tools": entity_dict.get("tools", 0),
                        "total": sum(entity_dict.values()),
                        "by_type": result
                    }
                }

        except Exception as e:
            return {"success": False, "error": str(e), "data": {
                "methods": 0, "datasets": 0, "metrics": 0, "concepts": 0,
                "tools": 0, "total": 0, "by_type": []
            }}

    def get_embedding_coverage(self) -> Dict[str, Any]:
        """Get embedding generation statistics.

        Returns:
            Dictionary with 'success', 'error', and 'data' keys
        """
        try:
            with self.driver.session() as session:
                papers_result = session.run("""
                    MATCH (p:Paper)
                    WITH
                        count(CASE WHEN p.title_embedding_nomic_v2 IS NOT NULL OR p.abstract_embedding_nomic_v2 IS NOT NULL THEN 1 END) as nomic,
                        count(CASE WHEN p.title_embedding_mxbai_large IS NOT NULL OR p.abstract_embedding_mxbai_large IS NOT NULL THEN 1 END) as mxbai,
                        count(CASE WHEN p.title_embedding_bge_m3 IS NOT NULL OR p.abstract_embedding_bge_m3 IS NOT NULL THEN 1 END) as bge,
                        count(p) as total
                    RETURN nomic, mxbai, bge, total
                """).single()

                if papers_result:
                    total = papers_result["total"]
                    nomic = papers_result["nomic"]
                    mxbai = papers_result["mxbai"]
                    bge = papers_result["bge"]

                    all_models = sum([
                        nomic if mxbai > 0 and bge > 0 else 0,
                        mxbai if nomic > 0 and bge > 0 else 0,
                        bge if nomic > 0 and mxbai > 0 else 0
                    ])
                    partial = total - all_models - (nomic == 0 and mxbai == 0 and bge == 0)
                    none = total - nomic - mxbai - bge

                    return {
                        "success": True,
                        "error": None,
                        "data": {
                            "total": total,
                            "all_models": all_models,
                            "partial": partial,
                            "none": none,
                            "nomic": nomic,
                            "mxbai": mxbai,
                            "bge": bge
                        }
                    }
                return {"success": True, "error": None, "data": {"total": 0, "all_models": 0, "partial": 0, "none": 0}}

        except Exception as e:
            return {"success": False, "error": str(e), "data": {"total": 0, "all_models": 0, "partial": 0, "none": 0}}

    def get_recent_activity(self, days: int = 30) -> Dict[str, Any]:
        """Get paper addition activity over time.

        Returns:
            Dictionary with 'success', 'error', and 'data' keys
        """
        try:
            with self.driver.session() as session:
                since = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
                result = session.run("""
                    MATCH (p:Paper)
                    WHERE p.submission_date IS NOT NULL
                      AND substring(p.submission_date, 0, 10) >= $since
                    RETURN substring(p.submission_date, 0, 10) as date, count(p) as count
                    ORDER BY date ASC
                """, since=since).data()

                return {"success": True, "error": None, "data": result}

        except Exception as e:
            return {"success": False, "error": str(e), "data": []}

    # ============ Database Tab Queries ============

    def get_node_relationship_counts(self) -> Dict[str, Any]:
        """Get node and relationship counts for schema overview.

        Returns:
            Dictionary with 'success', 'error', and 'data' keys
        """
        try:
            with self.driver.session() as session:
                node_result = session.run("""
                    MATCH (n)
                    RETURN labels(n)[0] as label, count(n) as count
                    ORDER BY count DESC
                """).data()

                rel_result = session.run("""
                    MATCH ()-[r]->()
                    RETURN type(r) as type, count(r) as count
                    ORDER BY count DESC
                """).data()

                return {
                    "success": True,
                    "error": None,
                    "data": {
                        "nodes": node_result,
                        "relationships": rel_result
                    }
                }

        except Exception as e:
            return {"success": False, "error": str(e), "data": {"nodes": [], "relationships": []}}

    def get_category_stats(self) -> Dict[str, Any]:
        """Get detailed statistics by category with most influential paper per category.

        Uses a single query to avoid N+1 pattern when fetching influential papers.

        Returns:
            Dictionary with 'success', 'error', and 'data' keys
        """
        try:
            with self.driver.session() as session:
                # Single query using COLLECT to get stats and influential paper per category
                result = session.run("""
                    MATCH (p:Paper)
                    WITH p.primary_category as category,
                         count(p) as paper_count,
                         avg(count { (p)<-[:CITES]-() }) as avg_citations,
                         collect({
                             arxiv_id: p.arxiv_id,
                             title: p.title,
                             citations: count { (p)<-[:CITES]-() }
                         }) as papers
                    WITH category, paper_count, round(avg_citations, 2) as avg_citations,
                         reduce(max_paper = papers[0], paper IN papers |
                             CASE WHEN paper.citations > max_paper.citations THEN paper ELSE max_paper END
                         ) as most_influential
                    RETURN category, paper_count, avg_citations,
                           most_influential.arxiv_id as influential_arxiv_id,
                           most_influential.title as influential_title,
                           most_influential.citations as influential_citations
                    ORDER BY paper_count DESC
                """).data()

                # Format results
                categories = []
                for row in result:
                    cat_data = {
                        "category": row["category"],
                        "paper_count": row["paper_count"],
                        "avg_citations": row["avg_citations"]
                    }
                    if row.get("influential_arxiv_id"):
                        cat_data["most_influential"] = {
                            "arxiv_id": row["influential_arxiv_id"],
                            "title": row["influential_title"],
                            "citations": row["influential_citations"]
                        }
                    categories.append(cat_data)

                return {"success": True, "error": None, "data": categories}

        except Exception as e:
            return {"success": False, "error": str(e), "data": []}

    def get_top_entities(self, entity_type: Optional[str] = None, limit: int = 10) -> Dict[str, Any]:
        """Get top entities by mention count.

        Returns:
            Dictionary with 'success', 'error', and 'data' keys
        """
        try:
            with self.driver.session() as session:
                if entity_type:
                    result = session.run("""
                        MATCH (e:Entity {type: $entity_type})
                        MATCH (p:Paper)-[:MENTIONS]->(e)
                        RETURN e.name as name, e.type as type, count(DISTINCT p) as paper_count
                        ORDER BY paper_count DESC LIMIT $limit
                    """, entity_type=entity_type, limit=limit).data()
                else:
                    result = session.run("""
                        MATCH (e:Entity)
                        MATCH (p:Paper)-[:MENTIONS]->(e)
                        RETURN e.name as name, e.type as type, count(DISTINCT p) as paper_count
                        ORDER BY paper_count DESC LIMIT $limit
                    """, limit=limit).data()

                return {"success": True, "error": None, "data": result}

        except Exception as e:
            return {"success": False, "error": str(e), "data": []}

    # ============ Pipeline Tab Queries ============

    def get_pipeline_status(self) -> Dict[str, Any]:
        """Get current pipeline status and recent jobs.

        Returns:
            Dictionary with 'success', 'error', and 'data' keys
        """
        try:
            with self.driver.session() as session:
                # Check for in-progress jobs (stored as metadata nodes)
                active_result = session.run("""
                    MATCH (j:Job {status: 'running'})
                    OPTIONAL MATCH (p:Paper)-[:IN_JOB]->(j)
                    RETURN j.job_id as job_id, j.stage as stage, j.started_at as started_at,
                           count(p) as processed
                """).data()

                # Get recent completed jobs
                history_result = session.run("""
                    MATCH (j:Job)
                    WHERE j.status IN ['completed', 'failed']
                    RETURN j.job_id as job_id, j.categories as categories,
                           j.total_papers as total_papers, j.duration as duration,
                           j.status as status, j.completed_at as completed_at
                    ORDER BY j.completed_at DESC LIMIT 50
                """).data()

                return {
                    "success": True,
                    "error": None,
                    "data": {
                        "active_jobs": active_result,
                        "job_history": history_result
                    }
                }

        except Exception as e:
            return {"success": False, "error": str(e), "data": {"active_jobs": [], "job_history": []}}

    def get_pipeline_health(self) -> Dict[str, Any]:
        """Get pipeline health metrics.

        Returns:
            Dictionary with 'success', 'error', and 'data' keys
        """
        try:
            with self.driver.session() as session:
                total_result = session.run("""
                    MATCH (j:Job)
                    WHERE j.status IN ['completed', 'failed']
                    RETURN count(j) as total
                """).single()

                failed_result = session.run("""
                    MATCH (j:Job {status: 'failed'})
                    WHERE j.completed_at > datetime() - duration('P30D')
                    RETURN count(j) as count
                """).single()

                if total_result and total_result["total"] > 0:
                    success_rate = ((total_result["total"] - (failed_result["count"] if failed_result else 0))
                                    / total_result["total"]) * 100
                else:
                    success_rate = 100

                return {
                    "success": True,
                    "error": None,
                    "data": {
                        "total_jobs": total_result["total"] if total_result else 0,
                        "recent_failures": failed_result["count"] if failed_result else 0,
                        "success_rate": round(success_rate, 1)
                    }
                }

        except Exception as e:
            return {"success": False, "error": str(e), "data": {"total_jobs": 0, "recent_failures": 0, "success_rate": 100}}

    # ============ System Health Queries ============

    def test_neo4j_connection(self) -> Dict[str, Any]:
        """Test Neo4j connection and get database info.

        Returns:
            Dictionary with connection status and response time
        """
        start_time = datetime.now()
        try:
            with self.driver.session() as session:
                result = session.run("RETURN 1 as test").single()
                response_time = (datetime.now() - start_time).total_seconds() * 1000

                # Get database size info
                size_result = session.run("""
                    CALL db.info() YIELD name, value
                    WHERE name IN ['storeSize', 'transactionLogSize']
                    RETURN name, value
                """).data()

                return {
                    "connected": True,
                    "response_time_ms": round(response_time, 2),
                    "database_info": size_result
                }
        except Exception as e:
            return {
                "connected": False,
                "error": str(e),
                "response_time_ms": -1
            }

    def get_active_queries(self) -> Dict[str, Any]:
        """Get currently executing queries.

        Returns:
            Dictionary with 'success', 'error', and 'data' keys
        """
        try:
            with self.driver.session() as session:
                result = session.run("""
                    CALL db.listQueries() YIELD queryId, query, username, elapsedTime
                    RETURN queryId, substring(query, 0, 100) as query, username, elapsedTime
                """).data()

                return {"success": True, "error": None, "data": result}

        except Exception as e:
            return {"success": False, "error": str(e), "data": []}


# Convenience function for quick access
def get_dashboard_queries() -> DashboardQueries:
    """Get a new DashboardQueries instance."""
    return DashboardQueries()