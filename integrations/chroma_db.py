import logging
import json
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

CATEGORY_ALIASES = {
    "book": "Books",
    "books": "Books",
    "books and notebooks": "Books",
    "notebooks": "Books",
    "pad": "Pads",
    "pads": "Pads",
    "writing and scribbling pads": "Pads",
    "computer stationery": "Computer Stationery",
    "computer stationeries": "Computer Stationery",
    "paper": "Paper",
    "printing paper and speciality paper": "Paper",
    "printed material": "Printed Materials",
    "printed materials": "Printed Materials",
    "packaging": "Packaging",
    "packaging products": "Packaging",
}


class ChromaKnowledgeBase:
    def __init__(self, persist_directory: Path, catalogue_file: Path) -> None:
        self.persist_directory = persist_directory
        self.catalogue_file = catalogue_file
        self._collection: Any | None = None
        self._products: dict[str, dict[str, Any]] = {}

    def initialize(self) -> None:
        import chromadb

        if not self.catalogue_file.is_file():
            raise FileNotFoundError(
                f"Knowledge catalogue not found: {self.catalogue_file}"
            )
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(self.persist_directory))
        self._collection = client.get_or_create_collection(
            name="yash_graphix_knowledge",
            metadata={"hnsw:space": "cosine"},
        )
        with self.catalogue_file.open("r", encoding="utf-8") as file:
            records = json.load(file)
        ids = []
        documents = []
        metadatas = []
        self._products.clear()
        for item in records:
            record_id = item["id"]
            record_type = item.get("record_type", "knowledge")
            source_url = item["source_url"]
            metadata = {
                "record_type": record_type,
                "source_url": source_url,
            }
            if record_type == "product":
                product = dict(item)
                self._products[record_id] = product
                metadata.update(
                    {
                        "category": item["category"],
                        "product_name": item["product_name"],
                        "aliases_json": json.dumps(item.get("aliases", [])),
                        "required_fields_json": json.dumps(
                            item.get("required_fields", [])
                        ),
                        "verification_fields_json": json.dumps(
                            item.get("verification_fields", [])
                        ),
                        "published_options_json": json.dumps(
                            item.get("published_options", {})
                        ),
                    }
                )
                product_text = " ".join(
                    [
                        item["product_name"],
                        item["category"],
                        " ".join(item.get("aliases", [])),
                        item["description"],
                        " ".join(
                            f"{field}: {', '.join(options)}"
                            for field, options in item.get(
                                "published_options", {}
                            ).items()
                        ),
                    ]
                )
                documents.append(product_text)
            else:
                documents.append(item["text"])
            ids.append(record_id)
            metadatas.append(metadata)

        existing_ids = set(self._collection.get()["ids"])
        stale_ids = existing_ids - set(ids)
        if stale_ids:
            self._collection.delete(ids=sorted(stale_ids))
        self._collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        logger.info("Chroma knowledge base indexed %d catalogue records", len(records))

    def retrieve(self, query: str, limit: int = 3) -> list[dict[str, str]]:
        if self._collection is None:
            raise RuntimeError("Chroma knowledge base has not been initialized.")
        result = self._collection.query(
            query_texts=[query],
            n_results=limit,
            include=["documents", "distances", "metadatas"],
        )
        documents = result.get("documents", [[]])[0]
        distances = result.get("distances", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        matches = []
        for document, distance, metadata in zip(documents, distances, metadatas):
            if distance <= 0.9:
                matches.append(
                    {
                        "text": document,
                        "source": str(
                            metadata.get("source_url", "knowledge base")
                        ),
                    }
                )
        return matches

    def find_products(
        self, query: str, category: str | None = None, limit: int = 8
    ) -> list[dict[str, Any]]:
        if self._collection is None:
            raise RuntimeError("Chroma knowledge base has not been initialized.")
        canonical_category = CATEGORY_ALIASES.get(
            (category or "").strip().casefold()
        )
        where: dict[str, Any] = {"record_type": {"$eq": "product"}}
        if canonical_category:
            where = {
                "$and": [
                    {"record_type": {"$eq": "product"}},
                    {"category": {"$eq": canonical_category}},
                ]
            }
        result = self._collection.query(
            query_texts=[query],
            n_results=limit,
            where=where,
            include=["documents", "distances", "metadatas"],
        )
        ids = result.get("ids", [[]])[0]
        documents = result.get("documents", [[]])[0]
        distances = result.get("distances", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        candidates = []
        for record_id, document, distance, metadata in zip(
            ids, documents, distances, metadatas
        ):
            product = self._products.get(record_id)
            if not product:
                continue
            candidates.append(
                {
                    **product,
                    "text": document,
                    "distance": float(distance),
                }
            )
        return candidates
