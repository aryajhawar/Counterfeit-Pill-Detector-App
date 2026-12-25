import torch
import torch.nn.functional as F


def multihead_loss(
    consumer_outputs,
    reference_outputs,
    appearance_labels,
    pill_labels,
    temperature=0.07,
    triplet_margin=0.2
):

    consumer_features = consumer_outputs[
        "features"
    ]

    reference_features = reference_outputs[
        "features"
    ]


    # =====================================
    # 1. CLASSIFICATION LOSS
    # =====================================

    classification_loss = (

        F.cross_entropy(
            consumer_outputs[
                "classification_logits"
            ],
            appearance_labels
        )

        +

        F.cross_entropy(
            reference_outputs[
                "classification_logits"
            ],
            appearance_labels
        )

    ) / 2


    # =====================================
    # 2. ARCFACE LOSS
    # =====================================

    arcface_loss = (

        F.cross_entropy(
            consumer_outputs[
                "arcface_logits"
            ],
            appearance_labels
        )

        +

        F.cross_entropy(
            reference_outputs[
                "arcface_logits"
            ],
            appearance_labels
        )

    ) / 2


    # =====================================
    # 3. CONTRASTIVE LOSS
    # =====================================

    similarities = (
        consumer_features
        @ reference_features.T
    )

    batch_size = similarities.size(0)

    targets = torch.arange(
        batch_size,
        device=similarities.device
    )

    same_pill = (
        pill_labels.unsqueeze(0)
        == pill_labels.unsqueeze(1)
    )

    diagonal = torch.eye(
        batch_size,
        device=similarities.device,
        dtype=torch.bool
    )

    logits = similarities / temperature

    logits = logits.masked_fill(
        same_pill & ~diagonal,
        -1e4
    )

    contrastive_loss = (

        F.cross_entropy(
            logits,
            targets
        )

        +

        F.cross_entropy(
            logits.T,
            targets
        )

    ) / 2


    # =====================================
    # 4. ONLINE HARD NEGATIVE TRIPLET LOSS
    # =====================================

    positive_scores = (
        similarities.diagonal()
    )

    negative_scores = similarities.masked_fill(
        same_pill,
        -1e4
    )

    hardest_negative_scores = (
        negative_scores.max(dim=1).values
    )

    valid_rows = (
        (~same_pill).any(dim=1)
    )

    triplet_values = F.relu(
        hardest_negative_scores
        - positive_scores
        + triplet_margin
    )

    triplet_loss = (

        triplet_values
        * valid_rows.float()

    ).sum() / valid_rows.sum().clamp(min=1)


    # =====================================
    # COMBINED LOSS
    # =====================================

    total_loss = (

        1.0 * classification_loss

        + 0.1 * arcface_loss

        + 1.0 * contrastive_loss

        + 1.0 * triplet_loss

    )


    return {
        "loss": total_loss,
        "classification": classification_loss,
        "arcface": arcface_loss,
        "contrastive": contrastive_loss,
        "triplet": triplet_loss
    }