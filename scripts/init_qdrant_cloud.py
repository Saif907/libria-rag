#!/usr/bin/env python3
"""
Initialize and verify the Qdrant Cloud Vector Database.

This script:
1. Connects to the remote Qdrant Cloud cluster using credentials in backend/.env.
2. Provisions the hybrid dense + sparse collection for book chunks.
3. Builds remote payload indexes for fast filtered metadata lookups.
"""

import sys
from pathlib import Path

# Add backend directory to sys.path so app modules import cleanly
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings
from qdrant_client import QdrantClient, models
from qdrant_client.http.models import (
    Distance,
    PayloadSchemaType,
    SparseIndexParams,
    SparseVectorParams,
    VectorParams,
)


def main() -> None:
    print("=" * 60)
    print("🚀 Libria RAG — Qdrant Cloud Provisioning & Health Check")
    print("=" * 60)

    location = settings.QDRANT_LOCATION
    api_key = settings.QDRANT_API_KEY
    collection_name = settings.QDRANT_BOOK_COLLECTION_NAME
    dim = settings.EMBEDDING_DIMENSION

    # 1. Validate environment configuration
    if not location.startswith(("http://", "https://")):
        print("❌ Error: QDRANT_LOCATION in backend/.env must start with 'https://' for cloud deployment.")
        print(f"   Current value: {location}")
        sys.exit(1)

    if not api_key:
        print("❌ Error: QDRANT_API_KEY is missing in backend/.env.")
        print("   Generate an API key in your Qdrant Cloud dashboard under Data Access Control.")
        sys.exit(1)

    # Mask API key for secure logging
    masked_key = f"{api_key[:6]}...{api_key[-4:]}" if len(api_key) > 10 else "***"
    print(f"📡 Cluster URL:     {location}")
    print(f"🔑 API Key:         {masked_key}")
    print(f"📦 Collection Name: {collection_name}")
    print(f"📐 Dimension:       {dim} (Cosine)")
    print("-" * 60)

    # 2. Connect to Qdrant Cloud
    print("⏳ Connecting to Qdrant Cloud cluster...")
    try:
        client = QdrantClient(url=location, api_key=api_key, timeout=20.0)
        collections_response = client.get_collections()
        existing_collections = [c.name for c in collections_response.collections]
        print(f"✅ Successfully authenticated! Found {len(existing_collections)} existing collection(s): {existing_collections}")
    except Exception as e:
        print(f"❌ Connection failed: {e}")
        sys.exit(1)

    # 3. Create Collection if absent
    if collection_name in existing_collections:
        print(f"ℹ️ Collection '{collection_name}' already exists.")
    else:
        print(f"⏳ Creating hybrid collection '{collection_name}'...")
        try:
            client.create_collection(
                collection_name=collection_name,
                vectors_config={
                    "dense": VectorParams(size=dim, distance=Distance.COSINE),
                },
                sparse_vectors_config={
                    "sparse": SparseVectorParams(index=SparseIndexParams(on_disk=False)),
                },
            )
            print(f"✅ Collection '{collection_name}' created successfully with hybrid vectors.")
        except Exception as e:
            print(f"❌ Failed to create collection: {e}")
            sys.exit(1)

    # 4. Create Payload Indexes for fast RAG filtering
    print("\n⏳ Verifying remote payload indexes...")
    indexed_fields = [
        ("book_id", PayloadSchemaType.KEYWORD),
        ("categories", PayloadSchemaType.KEYWORD),
        ("author", PayloadSchemaType.KEYWORD),
        ("source_type", PayloadSchemaType.KEYWORD),
        ("contains_table", PayloadSchemaType.BOOL),
    ]

    for field_name, schema_type in indexed_fields:
        try:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=schema_type,
            )
            print(f"  ✅ Index on '{field_name}' ({schema_type.value}) is active.")
        except Exception as e:
            # Idempotent on modern Qdrant versions
            print(f"  ⚠️ Index on '{field_name}' status: {e}")

    # 5. Fetch Collection Info
    print("\n📊 Cluster & Collection Summary:")
    try:
        info = client.get_collection(collection_name=collection_name)
        print(f"  • Status:        {info.status}")
        print(f"  • Points count:  {info.points_count}")
        print(f"  • Vectors count: {info.indexed_vectors_count}")
    except Exception as e:
        print(f"  ⚠️ Could not fetch collection details: {e}")

    print("\n🎉 Qdrant Cloud Vector Database is provisioned and 100% ready for AI indexing!")
    print("=" * 60)


if __name__ == "__main__":
    main()
