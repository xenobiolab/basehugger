"""
sb_data_augment.py

Resolve Dorado-input corruption kwargs for CTC ModelDataset from hyperparameter mappings.

Naming convention (binary chunk label):
  - dna  = label == 0  (unmodified / DNA-only training target at focus)
  - xna  = label == 1  (modified / X at focus in target)

Non-focus = all full-context Dorado positions except the signal-center (focus) index.

By: J. R. Sumabat, G. M. Loia
Updated: 12/6/26
"""


def resolve_ctc_dorado_augmentation_kwargs(params):
    """
    Build keyword arguments for ModelDataset(..., **kwargs).

    params: mapping with keys like sb_hyperparams (e.g. globals() after
    `from sb_hyperparams import *`, or vars(sb_hyperparams)).
    """
    p = params
    mfb = bool(p.get("model_mask_focus_base", False))

    def _focus_mask_dna():
        v = p.get("model_ctc_focus_mask_prob_dna")
        if v is None:
            v = p.get("model_ctc_focus_mask_prob_unmod")
        if v is None:
            return 1.0 if mfb else 0.0
        return float(v)

    def _focus_mask_xna():
        v = p.get("model_ctc_focus_mask_prob_xna")
        if v is None:
            v = p.get("model_ctc_focus_mask_prob_mod")
        if v is None:
            return 1.0 if mfb else 0.0
        return float(v)

    def _focus_mut_dna():
        v = p.get("model_ctc_focus_mutate_prob_dna")
        if v is None:
            v = p.get("model_ctc_focus_mutate_prob_unmod", 0.0)
        return float(v)

    def _focus_mut_xna():
        v = p.get("model_ctc_focus_mutate_prob_xna")
        if v is None:
            v = p.get("model_ctc_focus_mutate_prob_mod", 0.0)
        return float(v)

    # Legacy single rates (apply to both labels if per-label non-focus not set)
    leg_sub = p.get("model_ctc_p_substitute")
    if leg_sub is None:
        leg_sub = p.get("model_ctc_nonfocus_mutate_prob", 0.0)
    leg_sub = float(leg_sub if leg_sub is not None else 0.0)

    leg_mask = p.get("model_ctc_p_mask_extra")
    if leg_mask is None:
        leg_mask = p.get("model_ctc_nonfocus_mask_prob", 0.0)
    leg_mask = float(leg_mask if leg_mask is not None else 0.0)

    nm_dna = p.get("model_ctc_nonfocus_mutate_prob_dna")
    if nm_dna is None:
        nm_dna = leg_sub
    else:
        nm_dna = float(nm_dna)

    nmask_dna = p.get("model_ctc_nonfocus_mask_prob_dna")
    if nmask_dna is None:
        nmask_dna = leg_mask
    else:
        nmask_dna = float(nmask_dna)

    nm_xna = p.get("model_ctc_nonfocus_mutate_prob_xna")
    if nm_xna is None:
        nm_xna = leg_sub
    else:
        nm_xna = float(nm_xna)

    nmask_xna = p.get("model_ctc_nonfocus_mask_prob_xna")
    if nmask_xna is None:
        nmask_xna = leg_mask
    else:
        nmask_xna = float(nmask_xna)

    inc_x = p.get("model_ctc_focus_mutate_include_x_on_dna")
    if inc_x is None:
        inc_x = p.get("model_ctc_focus_mutate_include_x_unmod", False)
    inc_x = bool(inc_x)

    eval_mask = bool(p.get("model_ctc_eval_mask_focus", True))

    # MDLM-style non-focus: scale mutate/mask by t per sample (default off = legacy behavior)
    mdlm_on = p.get("model_ctc_nonfocus_mdlm_variable_t")
    if mdlm_on is None:
        mdlm_on = False
    mdlm_on = bool(mdlm_on)

    mdlm_dist = p.get("model_ctc_nonfocus_mdlm_t_distribution", "uniform")
    if mdlm_dist is None:
        mdlm_dist = "uniform"
    mdlm_dist = str(mdlm_dist).lower().strip()

    def _f(name, default):
        v = p.get(name, default)
        return float(v if v is not None else default)

    mdlm_beta_a = _f("model_ctc_nonfocus_mdlm_beta_a", 1.0)
    mdlm_beta_b = _f("model_ctc_nonfocus_mdlm_beta_b", 1.0)
    mdlm_t_min = _f("model_ctc_nonfocus_mdlm_t_min", 0.0)
    mdlm_t_max = _f("model_ctc_nonfocus_mdlm_t_max", 1.0)

    return {
        "nonfocus_mutate_prob_dna": nm_dna,
        "nonfocus_mask_prob_dna": nmask_dna,
        "nonfocus_mutate_prob_xna": nm_xna,
        "nonfocus_mask_prob_xna": nmask_xna,
        "focus_mask_prob_dna": _focus_mask_dna(),
        "focus_mutate_prob_dna": _focus_mut_dna(),
        "focus_mask_prob_xna": _focus_mask_xna(),
        "focus_mutate_prob_xna": _focus_mut_xna(),
        "focus_mutate_include_x_on_dna": inc_x,
        "eval_mask_focus": eval_mask,
        "nonfocus_mdlm_variable_t": mdlm_on,
        "nonfocus_mdlm_t_distribution": mdlm_dist,
        "nonfocus_mdlm_beta_a": mdlm_beta_a,
        "nonfocus_mdlm_beta_b": mdlm_beta_b,
        "nonfocus_mdlm_t_min": mdlm_t_min,
        "nonfocus_mdlm_t_max": mdlm_t_max,
    }

