from abc import ABC, abstractmethod

from jobfinder.storage.models import Job


class BaseSource(ABC):
    """Abstract base for all job sources."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique source identifier."""

    @abstractmethod
    async def fetch(self, queries: list[str], location: str = "") -> list[Job]:
        """Fetch jobs matching the given queries.

        Parameters
        ----------
        queries:
            Search query strings.
        location:
            Optional location filter.

        Returns
        -------
        list[Job]
            Discovered job listings.
        """
