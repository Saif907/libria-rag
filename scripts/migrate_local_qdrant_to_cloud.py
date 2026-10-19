#!/usr/bin/env python3
"""
Migrate pre-computed vector points from local Qdrant storage to Qdrant Cloud.

This script:
1. Reads all vector records, embeddings, and payloads from local `backend/qdrant_storage`.
2. Batches and upserts them directly into your Qdrant Cloud cluster.
3. Requires zero embedding API calls and preserves all pre-computed chunks.
"""

import sys
import time
from pathlib import Path
from typing import Optional

# Add backend directory to sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings
from qdrant_client import QdrantClient
from qdrant_client.http import models


def main() -> None:
    print("=" * 65)
    print("📦 Libria RAG — Local to Cloud Vector Database Migration")
    print("=" * 65)

    local_storage_path = BACKEND_DIR / "qdrant_storage"
    cloud_url = settings.QDRANT_LOCATION
    cloud_api_key = settings.QDRANT_API_KEY
    target_collection = settings.QDRANT_BOOK_COLLECTION_NAME

    if not local_storage_path.exists():
        print(f"❌ Error: Local Qdrant path not found at {local_storage_path}")
        sys.exit(1)

    if not cloud_url.startswith(("http://", "https://")) or not cloud_api_key:
        print("❌ Error: Valid QDRANT_LOCATION and QDRANT_API_KEY are required in backend/.env")
        sys.exit(1)

    # 1. Connect to Local Qdrant
    print(f"📂 Reading local Qdrant storage from: {local_storage_path}")
    try:
        local_client = QdrantClient(path=str(local_storage_path))
        local_collections = [c.name for c in local_client.get_collections().collections]
        print(f"✅ Local collections found: {local_collections}")
    except Exception as e:
        print(f"❌ Failed to read local storage: {e}")
        sys.exit(1)

    # Identify source collection
    source_collection = None
    for candidate in ["libria_rag", "libria_books"]:
        if candidate in local_collections:
            source_collection = candidate
            break

    if not source_collection:
        if local_collections:
            source_collection = local_collections[0]
        else:
            print("❌ No local collections found to migrate.")
            sys.exit(1)

    # 2. Inspect Source Collection
    source_info = local_client.get_collection(source_collection)
    total_local_points = source_info.points_count
    print(f"📊 Source Collection: '{source_collection}' ({total_local_points} points)")

    if total_local_points == 0:
        print("⚠️ Source collection has 0 points. Nothing to migrate.")
        sys.exit(0)

    # 3. Connect to Qdrant Cloud
    print(f"\n☁️ Connecting to Qdrant Cloud: {cloud_url}")
    try:
        cloud_client = QdrantClient(url=cloud_url, api_key=cloud_api_key, timeout=60.0)
        cloud_collections = [c.name for c in cloud_client.get_collections().collections]
        print(f"✅ Authenticated with Qdrant Cloud.")
    except Exception as e:
        print(f"❌ Failed to connect to Qdrant Cloud: {e}")
        sys.exit(1)

    # Verify or create target collection with matching schema
    if target_collection not in cloud_collections:
        print(f"⏳ Creating target collection '{target_collection}' on cloud...")
        cloud_client.create_collection(
            collection_name=target_collection,
            vectors_config=source_info.config.params.vectors,
            sparse_vectors_config=source_info.config.params.sparse_vectors,
        )
        print(f"✅ Created cloud collection '{target_collection}'.")

    # 4. Stream and Upsert Points in Batches
    batch_size = 100
    migrated_count = 0
    next_offset: Optional[models.Record] = None
    start_time = time.time()

    print(f"\n🚀 Starting batch migration to '{target_collection}' on Qdrant Cloud...")

    while True:
        # Scroll batch from local client
        records, next_offset = local_client.scroll(
            collection_name=source_collection,
            limit=batch_size,
            offset=next_offset,
            with_vectors=True,
            with_payload=True,
        )

        if not records:
            break

        # Convert to PointStruct for type-safe upsert
        points_to_upsert = [
            models.PointStruct(
                id=record.id,
                vector=record.vector,
                payload=record.payload,
            )
            for record in records
        ]

        # Upsert batch into Qdrant Cloud
        cloud_client.upsert(
            collection_name=target_collection,
            points=points_to_upsert,
            wait=True,
        )

        migrated_count += len(records)
        elapsed = time.time() - start_time
        pct = (migrated_count / total_local_points) * 100
        speed = migrated_count / max(elapsed, 0.1)

        sys.stdout.write(
            f"\r  ⏳ Migrated: {migrated_count}/{total_local_points} ({pct:.1f}%) | "
            f"Speed: {speed:.0f} pts/sec | Elapsed: {elapsed:.1f}s"
        )
        sys.stdout.flush()

        if next_offset is None:
            break

    total_time = time.time() - start_time
    print(f"\n\n✅ Successfully migrated {migrated_count} points in {total_time:.2f} seconds!")

    # 5. Verify Target Cloud Collection
    print("\n📊 Verifying Qdrant Cloud collection status...")
    cloud_info = cloud_client.get_collection(target_collection)
    print(f"  • Collection:    {target_collection}")
    print(f"  • Status:        {cloud_info.status}")
    print(f"  • Cloud Points:  {cloud_info.points_count}")
    print(f"  • Cloud Vectors: {cloud_info.indexed_vectors_count}")
    print("=" * 65)
    print("🎉 All local vectors are now deployed and live on Qdrant Cloud!")


if __name__ == "__main__":
    main()
