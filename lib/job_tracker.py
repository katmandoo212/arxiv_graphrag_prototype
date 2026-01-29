"""
Job tracker for pipeline monitoring.

Tracks pipeline jobs in Neo4j for dashboard visibility.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
import uuid

from neo4j import GraphDatabase
import yaml


class JobTracker:
    """Track pipeline jobs in Neo4j."""

    def __init__(self, config_path: str = "config/settings.yaml"):
        """Initialize job tracker with Neo4j connection."""
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        neo4j_config = config.get("neo4j", {})
        self.driver = GraphDatabase.driver(
            neo4j_config.get("uri", "bolt://localhost:7687"),
            auth=(
                neo4j_config.get("username", "neo4j"),
                neo4j_config.get("password", "password")
            ),
            database=neo4j_config.get("database", "neo4j")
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
            Job ID string
        """
        job_id = f"job_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{str(uuid.uuid4())[:8]}"
        started_at = datetime.now().isoformat()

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

        return job_id

    def update_job_stage(self, job_id: str, stage: str, processed: int = None):
        """
        Update the current stage of a job.

        Args:
            job_id: Job identifier
            stage: New pipeline stage
            processed: Number of papers processed so far
        """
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

    def add_paper_to_job(self, job_id: str, arxiv_id: str, stage: str = "processing"):
        """
        Associate a paper with a job.

        Args:
            job_id: Job identifier
            arxiv_id: arXiv paper ID
            stage: Processing stage for this paper
        """
        with self.driver.session() as session:
            session.run("""
                MATCH (p:Paper {arxiv_id: $arxiv_id})
                MATCH (j:Job {job_id: $job_id})
                MERGE (p)-[r:IN_JOB]->(j)
                SET r.stage = $stage
            """, job_id=job_id, arxiv_id=arxiv_id, stage=stage)

    def complete_job(self, job_id: str, processed_papers: int = None):
        """
        Mark a job as completed.

        Args:
            job_id: Job identifier
            processed_papers: Final count of processed papers
        """
        completed_at = datetime.now().isoformat()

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

    def fail_job(self, job_id: str, error_message: str):
        """
        Mark a job as failed.

        Args:
            job_id: Job identifier
            error_message: Error description
        """
        completed_at = datetime.now().isoformat()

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

    def increment_processed(self, job_id: str, count: int = 1):
        """
        Increment the processed papers count.

        Args:
            job_id: Job identifier
            count: Number to increment by
        """
        with self.driver.session() as session:
            session.run("""
                MATCH (j:Job {job_id: $job_id})
                SET j.processed_papers = j.processed_papers + $count
            """, job_id=job_id, count=count)

    def get_job_status(self, job_id: str) -> Optional[Dict[str, Any]]:
        """
        Get the current status of a job.

        Args:
            job_id: Job identifier

        Returns:
            Job status dictionary or None
        """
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

    def get_active_jobs(self) -> List[Dict[str, Any]]:
        """
        Get all currently running jobs.

        Returns:
            List of active job dictionaries
        """
        with self.driver.session() as session:
            result = session.run("""
                MATCH (j:Job {status: 'running'})
                OPTIONAL MATCH (p:Paper)-[:IN_JOB]->(j)
                RETURN j.job_id as job_id, j.stage as stage, j.started_at as started_at,
                       j.categories as categories, j.total_papers as total_papers,
                       j.processed_papers as processed_papers, count(p) as processed
            """)
            return [dict(record) for record in result]

    def get_job_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        """
        Get job history.

        Args:
            limit: Maximum number of jobs to return

        Returns:
            List of job dictionaries
        """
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