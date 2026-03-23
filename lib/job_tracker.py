"""
Job tracker for pipeline monitoring.

Tracks pipeline jobs in Neo4j for dashboard visibility.
"""

import os
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional
import uuid

from neo4j import GraphDatabase
import yaml

# Configure logging
logger = logging.getLogger(__name__)


class JobTracker:
    """Track pipeline jobs in Neo4j."""

    def __init__(self, config_path: str = "config/settings.yaml"):
        """Initialize job tracker with Neo4j connection.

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

    def create_job(
        self,
        categories: List[str],
        total_papers: int,
        stage: str = "started"
    ) -> str:
        """
        Create a new job tracking node.

        Args:
            categories: List of arXiv categories being processed
            total_papers: Total number of papers to process
            stage: Initial pipeline stage

        Returns:
            Job ID string, or empty string on failure
        """
        job_id = f"job_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{str(uuid.uuid4())[:8]}"
        started_at = datetime.now().isoformat()

        try:
            with self.driver.session() as session:
                session.run("""
                    CREATE (j:Job {
                        job_id: $job_id,
                        status: 'running',
                        stage: $stage,
                        categories: $categories,
                        total_papers: $total_papers,
                        processed_papers: 0,
                        started_at: $started_at,
                        completed_at: NULL,
                        duration: NULL,
                        error_message: NULL
                    })
                    RETURN j.job_id
                """, job_id=job_id, categories=categories, total_papers=total_papers,
                    stage=stage, started_at=started_at)

            logger.info(f"Created job {job_id} for categories {categories}")
            return job_id

        except Exception as e:
            logger.error(f"Failed to create job: {e}")
            return ""

    def update_job_stage(self, job_id: str, stage: str, processed: int = None) -> bool:
        """
        Update the current stage of a job.

        Args:
            job_id: Job identifier
            stage: New pipeline stage
            processed: Number of papers processed so far

        Returns:
            True if successful, False otherwise
        """
        try:
            with self.driver.session() as session:
                if processed is not None:
                    session.run("""
                        MATCH (j:Job {job_id: $job_id})
                        SET j.stage = $stage, j.processed_papers = $processed
                    """, job_id=job_id, stage=stage, processed=processed)
                else:
                    session.run("""
                        MATCH (j:Job {job_id: $job_id})
                        SET j.stage = $stage
                    """, job_id=job_id, stage=stage)

            logger.debug(f"Updated job {job_id} to stage {stage}")
            return True

        except Exception as e:
            logger.error(f"Failed to update job {job_id} stage: {e}")
            return False

    def add_paper_to_job(self, job_id: str, arxiv_id: str, stage: str = "processing") -> bool:
        """
        Associate a paper with a job.

        Args:
            job_id: Job identifier
            arxiv_id: arXiv paper ID
            stage: Processing stage for this paper

        Returns:
            True if successful, False otherwise
        """
        try:
            with self.driver.session() as session:
                session.run("""
                    MATCH (p:Paper {arxiv_id: $arxiv_id})
                    MATCH (j:Job {job_id: $job_id})
                    MERGE (p)-[r:IN_JOB]->(j)
                    SET r.stage = $stage
                """, job_id=job_id, arxiv_id=arxiv_id, stage=stage)

            logger.debug(f"Added paper {arxiv_id} to job {job_id}")
            return True

        except Exception as e:
            logger.error(f"Failed to add paper {arxiv_id} to job {job_id}: {e}")
            return False

    def complete_job(self, job_id: str, processed_papers: int = None) -> bool:
        """
        Mark a job as completed.

        Args:
            job_id: Job identifier
            processed_papers: Final count of processed papers

        Returns:
            True if successful, False otherwise
        """
        completed_at = datetime.now().isoformat()

        try:
            with self.driver.session() as session:
                result = session.run("""
                    MATCH (j:Job {job_id: $job_id})
                    SET j.status = 'completed',
                        j.stage = 'completed',
                        j.completed_at = $completed_at,
                        j.processed_papers = CASE WHEN $processed_papers IS NOT NULL
                            THEN $processed_papers ELSE j.processed_papers END
                    RETURN j.started_at as started_at
                """, job_id=job_id, completed_at=completed_at, processed_papers=processed_papers)

                record = result.single()
                if record and record["started_at"]:
                    started_at = datetime.fromisoformat(record["started_at"])
                    completed = datetime.fromisoformat(completed_at)
                    duration = (completed - started_at).total_seconds()

                    session.run("""
                        MATCH (j:Job {job_id: $job_id})
                        SET j.duration = toString($duration)
                    """, job_id=job_id, duration=duration)

            logger.info(f"Completed job {job_id}")
            return True

        except Exception as e:
            logger.error(f"Failed to complete job {job_id}: {e}")
            return False

    def fail_job(self, job_id: str, error_message: str) -> bool:
        """
        Mark a job as failed.

        Args:
            job_id: Job identifier
            error_message: Error description

        Returns:
            True if successful, False otherwise
        """
        completed_at = datetime.now().isoformat()

        try:
            with self.driver.session() as session:
                result = session.run("""
                    MATCH (j:Job {job_id: $job_id})
                    SET j.status = 'failed',
                        j.stage = 'failed',
                        j.completed_at = $completed_at,
                        j.error_message = $error_message
                    RETURN j.started_at as started_at
                """, job_id=job_id, completed_at=completed_at, error_message=error_message)

                record = result.single()
                if record and record["started_at"]:
                    started_at = datetime.fromisoformat(record["started_at"])
                    completed = datetime.fromisoformat(completed_at)
                    duration = (completed - started_at).total_seconds()

                    session.run("""
                        MATCH (j:Job {job_id: $job_id})
                        SET j.duration = toString($duration)
                    """, job_id=job_id, duration=duration)

            logger.error(f"Job {job_id} failed: {error_message}")
            return True

        except Exception as e:
            logger.error(f"Failed to mark job {job_id} as failed: {e}")
            return False

    def increment_processed(self, job_id: str, count: int = 1) -> bool:
        """
        Increment the processed papers count.

        Args:
            job_id: Job identifier
            count: Number to increment by

        Returns:
            True if successful, False otherwise
        """
        try:
            with self.driver.session() as session:
                session.run("""
                    MATCH (j:Job {job_id: $job_id})
                    SET j.processed_papers = j.processed_papers + $count
                """, job_id=job_id, count=count)

            return True

        except Exception as e:
            logger.error(f"Failed to increment processed count for job {job_id}: {e}")
            return False

    def get_job_status(self, job_id: str) -> Optional[Dict[str, Any]]:
        """
        Get the current status of a job.

        Args:
            job_id: Job identifier

        Returns:
            Job status dictionary or None on failure
        """
        try:
            with self.driver.session() as session:
                result = session.run("""
                    MATCH (j:Job {job_id: $job_id})
                    RETURN j
                """, job_id=job_id)
                record = result.single()
                if record:
                    node = record["j"]
                    return dict(node)
                return None

        except Exception as e:
            logger.error(f"Failed to get status for job {job_id}: {e}")
            return None

    def get_active_jobs(self) -> List[Dict[str, Any]]:
        """
        Get all currently running jobs.

        Returns:
            List of active job dictionaries
        """
        try:
            with self.driver.session() as session:
                result = session.run("""
                    MATCH (j:Job {status: 'running'})
                    OPTIONAL MATCH (p:Paper)-[:IN_JOB]->(j)
                    RETURN j.job_id as job_id, j.stage as stage, j.started_at as started_at,
                           j.categories as categories, j.total_papers as total_papers,
                           j.processed_papers as processed_papers, count(p) as processed
                """)
                return [dict(record) for record in result]

        except Exception as e:
            logger.error(f"Failed to get active jobs: {e}")
            return []

    def get_job_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        """
        Get job history.

        Args:
            limit: Maximum number of jobs to return

        Returns:
            List of job dictionaries
        """
        try:
            with self.driver.session() as session:
                result = session.run("""
                    MATCH (j:Job)
                    WHERE j.status IN ['completed', 'failed']
                    RETURN j.job_id as job_id, j.categories as categories,
                           j.total_papers as total_papers, j.processed_papers as processed_papers,
                           j.duration as duration, j.status as status, j.completed_at as completed_at,
                           j.error_message as error_message
                    ORDER BY j.completed_at DESC
                    LIMIT $limit
                """, limit=limit)
                return [dict(record) for record in result]

        except Exception as e:
            logger.error(f"Failed to get job history: {e}")
            return []