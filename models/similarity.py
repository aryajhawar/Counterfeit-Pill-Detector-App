import torch


def compare_pill_embeddings(
    query_embeddings,
    reference_embeddings
):

    # Compare front-to-front and back-to-back
    aligned_scores = (
        query_embeddings @ reference_embeddings.T
    )

    # Separate reference front and back features
    feature_dim = reference_embeddings.shape[1] // 2

    reference_front = reference_embeddings[:, :feature_dim]

    reference_back = reference_embeddings[:, feature_dim:]

    # Reverse the reference image order
    swapped_references = torch.cat(
        [reference_back, reference_front],
        dim=1
    )

    # Compare front-to-back and back-to-front
    swapped_scores = (
        query_embeddings @ swapped_references.T
    )

    # Keep the better orientation match
    scores = torch.maximum(
        aligned_scores,
        swapped_scores
    )

    return scores