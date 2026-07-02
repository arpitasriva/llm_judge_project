"""
Cost comparison: this stack (ChromaDB, self-hosted) vs a managed vector DB
(pricing modeled loosely on Pinecone's pod-based pricing as of your research
date -- UPDATE these constants with current numbers before submitting,
since pricing changes and the assignment wants YOUR stated assumptions).

Run: python eval/cost_comparison.py
"""

EMBEDDING_DIM = 1536  # text-embedding-3-small
BYTES_PER_FLOAT = 4

# ---- Managed DB assumptions (EDIT THESE, cite your source in the README) ----
MANAGED_POD_MONTHLY_COST = 70          # $/pod/month, e.g. Pinecone s1 pod
VECTORS_PER_POD = 5_000_000            # rough capacity per pod at this dim

# ---- Self-hosted assumptions ----
# ChromaDB persists to disk; cost = a small always-on VM to serve the API.
SELF_HOSTED_VM_MONTHLY_COST = 12       # e.g. a small cloud VM (2 vCPU/4GB)
# Disk cost is usually negligible at these scales but included for completeness.
DISK_COST_PER_GB_MONTH = 0.10


def vector_storage_gb(num_vectors):
    bytes_total = num_vectors * EMBEDDING_DIM * BYTES_PER_FLOAT
    return bytes_total / (1024 ** 3)


def managed_cost(num_vectors):
    pods_needed = max(1, -(-num_vectors // VECTORS_PER_POD))  # ceil division
    return pods_needed * MANAGED_POD_MONTHLY_COST


def self_hosted_cost(num_vectors):
    disk_cost = vector_storage_gb(num_vectors) * DISK_COST_PER_GB_MONTH
    return SELF_HOSTED_VM_MONTHLY_COST + disk_cost


if __name__ == "__main__":
    print(f"{'Vectors':>12} | {'Self-hosted ($/mo)':>20} | {'Managed ($/mo)':>16} | {'Savings':>10}")
    for n in [100_000, 1_000_000, 10_000_000]:
        sh = self_hosted_cost(n)
        mg = managed_cost(n)
        print(f"{n:>12,} | {sh:>20.2f} | {mg:>16.2f} | {mg - sh:>10.2f}")

    print(
        "\nNOTE: MANAGED_POD_MONTHLY_COST, VECTORS_PER_POD, and SELF_HOSTED_VM_MONTHLY_COST "
        "are placeholder assumptions. Look up current pricing for the specific managed DB "
        "you're comparing against (Pinecone/Qdrant Cloud/Weaviate Cloud) and update these "
        "constants + cite the source and date in your README before submitting."
    )
