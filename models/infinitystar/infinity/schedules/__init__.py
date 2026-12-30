# Copyright (c) 2025 FoundationVision
# SPDX-License-Identifier: MIT

import functools

from infinity.impl import RESTAR, normalize_args_for_model_impl, record_schedule_impl


def get_encode_decode_func(dynamic_scale_schedule):
    """The single place a schedule implementation is chosen.

    ``infinity_elegant`` is forked like the model files: the baseline gets
    upstream's version, ReSTAR gets ours. The returned
    ``get_scale_pack_info`` is wrapped so args are normalized to the selected
    implementation's convention here rather than in each entry point --
    ``context_from_largest_no`` means something different in the two, and a tool
    that forgets to translate it silently benchmarks a different history.
    """
    if dynamic_scale_schedule == 'infinity_star_interact':
        from infinity.schedules.infinity_star_interact import video_encode, video_decode, get_visual_rope_embeds, get_scale_pack_info
        record_schedule_impl('infinity.schedules.infinity_star_interact')
    elif 'infinity_elegant' in dynamic_scale_schedule:
        if RESTAR:
            from infinity.schedules.infinity_elegant_restar import video_encode, video_decode, get_visual_rope_embeds, get_scale_pack_info
            record_schedule_impl('infinity.schedules.infinity_elegant_restar')
        else:
            from infinity.schedules.infinity_elegant import video_encode, video_decode, get_visual_rope_embeds, get_scale_pack_info
            record_schedule_impl('infinity.schedules.infinity_elegant')
    else:
        raise NotImplementedError(f'dynamic_scale_schedule not implemented: {dynamic_scale_schedule}')

    @functools.wraps(get_scale_pack_info)
    def _get_scale_pack_info(scale_schedule, first_full_spatial_size_scale_index, args, *a, **kw):
        normalize_args_for_model_impl(args)
        return get_scale_pack_info(scale_schedule, first_full_spatial_size_scale_index, args, *a, **kw)

    return video_encode, video_decode, get_visual_rope_embeds, _get_scale_pack_info
