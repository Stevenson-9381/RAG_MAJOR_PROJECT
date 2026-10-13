"""pgvector chunks table

Revision ID: 0002
Revises: 0001
Create Date: 2026-10-13 00:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "0002"
down_revision: Union[str, None] = "0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        # Postgres only: make the migration a no-op on SQLite
        return

    # 1. Enable pgvector extension
    op.execute(sa.text("CREATE EXTENSION IF NOT EXISTS vector;"))

    # 2. Get EMBEDDING_DIM from the loaded embedding model
    from src.config import EMBEDDING_MODEL, FTS_CONFIG, HNSW_M, HNSW_EF_CONSTRUCTION
    dim = 384
    try:
        from src.ingest import get_embedding_model
        model = get_embedding_model()
        if hasattr(model, "client") and hasattr(model.client, "get_sentence_embedding_dimension"):
            dim = model.client.get_sentence_embedding_dimension()
        else:
            dim = len(model.embed_query("test"))
    except Exception:
        dim = 384

    # 3. Create chunks table
    # table chunks(id bigserial PK, user_id TEXT, filename TEXT, page INT,
    #   chunk_index INT, content TEXT, metadata JSONB, embedding
    #   vector(<EMBEDDING_DIM>), tsv tsvector GENERATED ALWAYS AS
    #   (to_tsvector('<FTS_CONFIG>', content)) STORED,
    #   UNIQUE(user_id, filename, chunk_index))
    create_table_sql = f"""
    CREATE TABLE IF NOT EXISTS chunks (
        id BIGSERIAL PRIMARY KEY,
        user_id TEXT NOT NULL,
        filename TEXT NOT NULL,
        page INT NOT NULL,
        chunk_index INT NOT NULL,
        content TEXT NOT NULL,
        metadata JSONB,
        embedding vector({dim}),
        tsv tsvector GENERATED ALWAYS AS (to_tsvector('{FTS_CONFIG}', content)) STORED,
        CONSTRAINT uq_chunks_user_filename_chunk UNIQUE (user_id, filename, chunk_index)
    );
    """
    op.execute(sa.text(create_table_sql))

    # 4. Indexes
    # btree (user_id, filename)
    op.execute(sa.text("CREATE INDEX IF NOT EXISTS ix_chunks_user_id_filename ON chunks (user_id, filename);"))
    # HNSW on embedding with vector_cosine_ops using the HNSW params
    op.execute(sa.text(f"""
    CREATE INDEX IF NOT EXISTS ix_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = {HNSW_M}, ef_construction = {HNSW_EF_CONSTRUCTION});
    """))
    # GIN on tsv
    op.execute(sa.text("CREATE INDEX IF NOT EXISTS ix_chunks_tsv ON chunks USING gin (tsv);"))

    # 5. Store the embedding model name in schema_meta
    op.execute(sa.text("""
        INSERT INTO schema_meta (key, value)
        VALUES ('embedding_model', :model)
        ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value
        WHERE schema_meta.value IS NULL;
    """), {"model": EMBEDDING_MODEL})


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return

    op.execute(sa.text("DROP TABLE IF EXISTS chunks CASCADE;"))
