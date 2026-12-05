"""Hashes da correção de apresentação aplicada ao protocolo congelado em 3a592d4."""

from pathlib import Path


# Registro de compatibilidade externo ao inventário cujo hash ele certifica.
REPORT_PATCH_HASHES = {
    str(Path("scripts/ppo_curriculum_evaluation.py")): (
        "cafbc58a02a6358f5c736451adf2986690f1444232c7b0795438a6cb0a9d73f3",
        "0ce5e83f8e30b063b078d4b8d8ceedb7010bc63e125e8e23484d71ea7f5e8404",
    ),
    str(Path("scripts/ppo_curriculum_protocol.py")): (
        "e638322d5fb400312064c5110dad07ffd4efb731111e8b0c5929c98d80bedbe2",
        "8d858b84cda7fe0d0ccf48321a58af174c94d1007131b52222f56736b0dcd432",
    ),
}
