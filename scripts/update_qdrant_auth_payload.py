#!/usr/bin/env python3
"""
Add multi-tenant authorization metadata to existing Qdrant Cloud points.

This script:
1. Creates remote payload indexes for `user_id` and `is_public` in Qdrant Cloud.
2. In-place updates all 5,291 points with your user UID and `is_public = True`.
3. Consumes ZERO embedding API tokens ($0 cost) and preserves all vector embeddings.
"""

import argparse
import sys
import time
from pathlib import Path

# Add backend directory to sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings
from qdrant_client import QdrantClient, models
from qdrant_client.http.models import PayloadSchemaType

DEFAULT_USER_ID = "0495ddf4-f683-4205-9ba9-6375329b0cc4"


def main() -> None:
    parser = argparse.ArgumentParser(description="Update authorization metadata on Qdrant points.")
    parser.add_argument(
        "--user-id",
        type=str,
        default=DEFAULT_USER_ID,
        help=f"User UID to associate with existing books (default: {DEFAULT_USER_ID})",
    )
    args = parser.parse_args()
    user_id = args.user_id

    print("=" * 65)
    print("🔐 Libria RAG — Qdrant Multi-Tenant Authorization Migration")
    print("=" * 65)

    cloud_url = settings.QDRANT_LOCATION
    cloud_api_key = settings.QDRANT_API_KEY
    collection_name = settings.QDRANT_BOOK_COLLECTION_NAME

    if not cloud_url or not cloud_url.startswith(("http://", "https://")):
        print(f"❌ Error: Invalid QDRANT_LOCATION: {cloud_url}")
        sys.exit(1)

    if not cloud_api_key:
        print("❌ Error: QDRANT_API_KEY is missing in backend/.env")
        sys.exit(1)

    masked_key = f"{cloud_api_key[:6]}...{cloud_api_key[-4:]}" if len(cloud_api_key) > 10 else "***"
    print(f"📡 Endpoint:   {cloud_url}")
    print(f"🔑 API Key:    {masked_key}")
    print(f"📦 Collection: {collection_name}")
    print(f"👤 User UID:   {user_id}")
    print(f"🌐 is_public:  True (baseline reference books)")
    print("-" * 65)

    # 1. Connect
    print("⏳ Connecting to Qdrant Cloud...")
    try:
        client = QdrantClient(url=cloud_url, api_key=cloud_api_key, timeout=20.0)
        coll_info = client.get_collection(collection_name)
        total_points = coll_info.points_count
        print(f"✅ Connected! Found {total_points:,} existing points in '{collection_name}'.")
    except Exception as e:
        print(f"❌ Connection failed: {e}")
        sys.exit(1)

    # 2. Create Payload Indexes for Multi-Tenancy
    print("\n⏳ Creating remote payload indexes for multi-tenant filtering...")
    new_indexes = [
        ("user_id", PayloadSchemaType.KEYWORD),
        ("is_public", PayloadSchemaType.BOOL),
    ]

    for field_name, schema_type in new_indexes:
        try:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=schema_type,
            )
            print(f"  ✅ Payload index created: '{field_name}' ({schema_type})")
        except Exception as e:
            if "already exists" in str(e).lower():
                print(f"  ℹ️ Index '{field_name}' already exists.")
            else:
                print(f"  ⚠️ Note for '{field_name}': {e}")

    # 3. Batch In-Place Metadata Update
    print(f"\n⏳ Updating metadata across {total_points:,} points in batches of 500...")
    batch_size = 500
    next_page_offset = None
    processed = 0
    start_time = time.perf_counter()

    payload_update = {
        "user_id": user_id,
        "is_public": True,
    }

    while True:
        records, next_page_offset = client.scroll(
            collection_name=collection_name,
            limit=batch_size,
            offset=next_page_offset,
            with_payload=False,
            with_vectors=False,
        )

        if not records:
            break

        point_ids = [record.id for record in records]
        client.set_payload(
            collection_name=collection_name,
            payload=payload_update,
            points=point_ids,
        )

        processed += len(point_ids)
        percent = (processed / total_points) * 100 if total_points else 100
        print(f"  • Updated {processed:,}/{total_points:,} points ({percent:.1f}%)")

        if next_page_offset is None:
            break

    elapsed = time.perf_counter() - start_time
    print(f"\n✅ Successfully updated {processed:,} points in {elapsed:.2f} seconds! ($0 API cost)")

    # 4. Verification
    print("\n⏳ Verifying updated points with filtered lookup...")
    verify_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="user_id",
                match=models.MatchValue(value=user_id),
            ),
            models.FieldCondition(
                key="is_public",
                match=models.MatchValue(value=True),
            ),
        ]
    )
    verified_count = client.count(collection_name=collection_name, count_filter=verify_filter, exact=True).count
    print(f"  • Verified Points matching user_id='{user_id}' & is_public=True: {verified_count:,}")

    # Sample check
    sample_records, _ = client.scroll(collection_name=collection_name, limit=1, with_payload=True, with_vectors=False)
    if sample_records:
        sample_payload = sample_records[0].payload or {}
        print(f"\n📋 Sample Point Payload Preview:")
        print(f"  • Point ID:   {sample_records[0].id}")
        print(f"  • Book ID:    {sample_payload.get('book_id')}")
        print(f"  • User ID:    {sample_payload.get('user_id')}")
        print(f"  • is_public:  {sample_payload.get('is_public')}")

    print("\n" + "=" * 65)
    print("🎉 Multi-tenant metadata migration complete!")
    print("All points are now tagged with user authorization.")
    print("=" * 65)


if __name__ == "__main__":
    main()
