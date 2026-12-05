"""مولّد تلقائياً — مكتبة piq لـ APL.

مكتبة piq للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية piq، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

PIQ_FUNCS = {
    "بيق_أساس_أساس_فيتور_متري": "piq.base.BaseFeatureMetric",
    "بيق_أساس_أساس_فيتور_متري_فوروارد": "piq.base.BaseFeatureMetric.forward",
    "بيق_أساس_أساس_فيتور_متري_كومبوت_فيتس": "piq.base.BaseFeatureMetric.compute_feats",
    "بيق_أساس_أساس_فيتور_متري_كومبوت_متري": "piq.base.BaseFeatureMetric.compute_metric",
    "بيق_بر_PR": "piq.pr.PR",
    "بيق_بر_PR_كومبوت_متري": "piq.pr.PR.compute_metric",
    "بيق_بياب_بي_APP": "piq.pieapp.PieAPP",
    "بيق_بياب_بي_APP_جلب_فيتوريس": "piq.pieapp.PieAPP.get_features",
    "بيق_بياب_بي_APP_فوروارد": "piq.pieapp.PieAPP.forward",
    "بيق_بياب_بي_APP_موديل": "piq.pieapp.PieAPPModel",
    "بيق_بياب_بي_APP_موديل_فوروارد": "piq.pieapp.PieAPPModel.forward",
    "بيق_بياب_بي_APP_موديل_كومبوت_فرق": "piq.pieapp.PieAPPModel.compute_difference",
    "بيق_بيرسيبتوال_DISTS": "piq.perceptual.DISTS",
    "بيق_بيرسيبتوال_DISTS_جلب_فيتوريس": "piq.perceptual.DISTS.get_features",
    "بيق_بيرسيبتوال_DISTS_ريبلاك_بولينج": "piq.perceptual.DISTS.replace_pooling",
    "بيق_بيرسيبتوال_DISTS_فوروارد": "piq.perceptual.DISTS.forward",
    "بيق_بيرسيبتوال_DISTS_كومبوت_ديستانك": "piq.perceptual.DISTS.compute_distance",
    "بيق_بيرسيبتوال_LPIPS": "piq.perceptual.LPIPS",
    "بيق_بيرسيبتوال_ستيل_لوس": "piq.perceptual.StyleLoss",
    "بيق_بيرسيبتوال_ستيل_لوس_جرام_ماتريكس": "piq.perceptual.StyleLoss.gram_matrix",
    "بيق_بيرسيبتوال_ستيل_لوس_كومبوت_ديستانك": "piq.perceptual.StyleLoss.compute_distance",
    "بيق_بيرسيبتوال_كونتينت_لوس": "piq.perceptual.ContentLoss",
    "بيق_بيرسيبتوال_كونتينت_لوس_جلب_فيتوريس": "piq.perceptual.ContentLoss.get_features",
    "بيق_بيرسيبتوال_كونتينت_لوس_ريبلاك_بولينج": "piq.perceptual.ContentLoss.replace_pooling",
    "بيق_بيرسيبتوال_كونتينت_لوس_فوروارد": "piq.perceptual.ContentLoss.forward",
    "بيق_بيرسيبتوال_كونتينت_لوس_كومبوت_ديستانك": "piq.perceptual.ContentLoss.compute_distance",
    "بيق_بيرسيبتوال_كونتينت_لوس_نورماليز": "piq.perceptual.ContentLoss.normalize",
    "بيق_تف_TV_لوس": "piq.tv.TVLoss",
    "بيق_تف_TV_لوس_فوروارد": "piq.tv.TVLoss.forward",
    "بيق_تف_إجمالي_فارياتيون": "piq.tv.total_variation",
    "بيق_جس_GS": "piq.gs.GS",
    "بيق_جس_GS_كومبوت_متري": "piq.gs.GS.compute_metric",
    "بيق_جس_ريلاتيف": "piq.gs.relative",
    "بيق_جس_لمرك_تابل": "piq.gs.lmrk_table",
    "بيق_جس_ويتنيس": "piq.gs.witness",
    "بيق_فونكتيونال_أساس_بو_فور_كومبليكس": "piq.functional.base.pow_for_complex",
    "بيق_فونكتيونال_أساس_جرادينت_طبّق": "piq.functional.base.gradient_map",
    "بيق_فونكتيونال_أساس_جلب_ميشجريد": "piq.functional.base.get_meshgrid",
    "بيق_فونكتيونال_أساس_سيميلاريتي_طبّق": "piq.functional.base.similarity_map",
    "بيق_فونكتيونال_أساس_كروب_باتشيس": "piq.functional.base.crop_patches",
    "بيق_فونكتيونال_أساس_يفتشيفت": "piq.functional.base.ifftshift",
    "بيق_فونكتيونال_ريسيز_بادينج": "piq.functional.resize.padding",
    "بيق_فونكتيونال_ريسيز_جاوسيان_كونتريبوتيون": "piq.functional.resize.gaussian_contribution",
    "بيق_فونكتيونال_ريسيز_جلب_بادينج": "piq.functional.resize.get_padding",
    "بيق_فونكتيونال_ريسيز_جلب_ويغت": "piq.functional.resize.get_weight",
    "بيق_فونكتيونال_ريسيز_دونسامبلينج_2_د": "piq.functional.resize.downsampling_2d",
    "بيق_فونكتيونال_ريسيز_ديسكريت_كيرنيل": "piq.functional.resize.discrete_kernel",
    "بيق_فونكتيونال_ريسيز_ريسيز_1_د": "piq.functional.resize.resize_1d",
    "بيق_فونكتيونال_ريسيز_ريشاب_اوتبوت": "piq.functional.resize.reshape_output",
    "بيق_فونكتيونال_ريسيز_ريشاب_تينسور": "piq.functional.resize.reshape_tensor",
    "بيق_فونكتيونال_ريسيز_ريشاب_ينبوت": "piq.functional.resize.reshape_input",
    "بيق_فونكتيونال_ريسيز_ريفليكت_بادينج": "piq.functional.resize.reflect_padding",
    "بيق_فونكتيونال_ريسيز_كاست_اوتبوت": "piq.functional.resize.cast_output",
    "بيق_فونكتيونال_ريسيز_كاست_ينبوت": "piq.functional.resize.cast_input",
    "بيق_فونكتيونال_ريسيز_كوبيك_كونتريبوتيون": "piq.functional.resize.cubic_contribution",
    "بيق_فونكتيونال_ريسيز_لينير_كونتريبوتيون": "piq.functional.resize.linear_contribution",
    "بيق_فونكتيونال_ريسيز_نيريست_كونتريبوتيون": "piq.functional.resize.nearest_contribution",
    "بيق_فونكتيونال_ريسيز_يمريسيز": "piq.functional.resize.imresize",
    "بيق_فونكتيونال_فيلتيرس_بريويت_صفّي": "piq.functional.filters.prewitt_filter",
    "بيق_فونكتيونال_فيلتيرس_بينوميال_صفّي_1_د": "piq.functional.filters.binomial_filter1d",
    "بيق_فونكتيونال_فيلتيرس_جاوسيان_صفّي": "piq.functional.filters.gaussian_filter",
    "بيق_فونكتيونال_فيلتيرس_ستشار_صفّي": "piq.functional.filters.scharr_filter",
    "بيق_فونكتيونال_فيلتيرس_متوسط_صفّي_2_د": "piq.functional.filters.average_filter2d",
    "بيق_فونكتيونال_فيلتيرس_هار_صفّي": "piq.functional.filters.haar_filter",
    "بيق_فونكتيونال_فيلتيرس_هان_صفّي": "piq.functional.filters.hann_filter",
    "بيق_فونكتيونال_كولاور_كونفيرسيون_رجب_2_كسيز": "piq.functional.colour_conversion.rgb2xyz",
    "بيق_فونكتيونال_كولاور_كونفيرسيون_رجب_2_لاب": "piq.functional.colour_conversion.rgb2lab",
    "بيق_فونكتيونال_كولاور_كونفيرسيون_رجب_2_لمن": "piq.functional.colour_conversion.rgb2lmn",
    "بيق_فونكتيونال_كولاور_كونفيرسيون_رجب_2_لهم": "piq.functional.colour_conversion.rgb2lhm",
    "بيق_فونكتيونال_كولاور_كونفيرسيون_رجب_2_يق": "piq.functional.colour_conversion.rgb2yiq",
    "بيق_فونكتيونال_كولاور_كونفيرسيون_كسيز_2_لاب": "piq.functional.colour_conversion.xyz2lab",
    "بيق_فونكتيونال_ليرس_L_2_بول_2_د": "piq.functional.layers.L2Pool2d",
    "بيق_فونكتيونال_ليرس_L_2_بول_2_د_فوروارد": "piq.functional.layers.L2Pool2d.forward",
    "بيق_فيتور_يكستراكتورس_فيد_ينسيبتيون_FID_ينسيبتيون_A": "piq.feature_extractors.fid_inception.FIDInceptionA",
    "بيق_فيتور_يكستراكتورس_فيد_ينسيبتيون_FID_ينسيبتيون_A_فوروارد": "piq.feature_extractors.fid_inception.FIDInceptionA.forward",
    "بيق_فيتور_يكستراكتورس_فيد_ينسيبتيون_FID_ينسيبتيون_C": "piq.feature_extractors.fid_inception.FIDInceptionC",
    "بيق_فيتور_يكستراكتورس_فيد_ينسيبتيون_FID_ينسيبتيون_C_فوروارد": "piq.feature_extractors.fid_inception.FIDInceptionC.forward",
    "بيق_فيتور_يكستراكتورس_فيد_ينسيبتيون_FID_ينسيبتيون_E_1": "piq.feature_extractors.fid_inception.FIDInceptionE1",
    "بيق_فيتور_يكستراكتورس_فيد_ينسيبتيون_FID_ينسيبتيون_E_1_فوروارد": "piq.feature_extractors.fid_inception.FIDInceptionE1.forward",
    "بيق_فيتور_يكستراكتورس_فيد_ينسيبتيون_FID_ينسيبتيون_E_2": "piq.feature_extractors.fid_inception.FIDInceptionE2",
    "بيق_فيتور_يكستراكتورس_فيد_ينسيبتيون_FID_ينسيبتيون_E_2_فوروارد": "piq.feature_extractors.fid_inception.FIDInceptionE2.forward",
    "بيق_فيتور_يكستراكتورس_فيد_ينسيبتيون_ينسيبتيون_V_3": "piq.feature_extractors.fid_inception.InceptionV3",
    "بيق_فيتور_يكستراكتورس_فيد_ينسيبتيون_ينسيبتيون_V_3_فوروارد": "piq.feature_extractors.fid_inception.InceptionV3.forward",
    "بيق_فيتور_يكستراكتورس_فيد_ينسيبتيون_ينسيبتيون_V_3_فيد_ينسيبتيون_ف_3": "piq.feature_extractors.fid_inception.InceptionV3.fid_inception_v3",
    "بيق_فيتور_يكستراكتورس_كليب_CLIP": "piq.feature_extractors.clip.CLIP",
    "بيق_فيتور_يكستراكتورس_كليب_CLIP_بويلد_اتينتيون_ماسك": "piq.feature_extractors.clip.CLIP.build_attention_mask",
    "بيق_فيتور_يكستراكتورس_كليب_CLIP_فوروارد": "piq.feature_extractors.clip.CLIP.forward",
    "بيق_فيتور_يكستراكتورس_كليب_CLIP_ينكود_نص": "piq.feature_extractors.clip.CLIP.encode_text",
    "بيق_فيتور_يكستراكتورس_كليب_CLIP_ينكود_يماج": "piq.feature_extractors.clip.CLIP.encode_image",
    "بيق_فيتور_يكستراكتورس_كليب_CLIP_ينيتياليز_باراميتيرس": "piq.feature_extractors.clip.CLIP.initialize_parameters",
    "بيق_فيتور_يكستراكتورس_كليب_اتينتيون_بول_2_د": "piq.feature_extractors.clip.AttentionPool2d",
    "بيق_فيتور_يكستراكتورس_كليب_اتينتيون_بول_2_د_فوروارد": "piq.feature_extractors.clip.AttentionPool2d.forward",
    "بيق_فيتور_يكستراكتورس_كليب_بوتلينيك": "piq.feature_extractors.clip.Bottleneck",
    "بيق_فيتور_يكستراكتورس_كليب_بوتلينيك_فوروارد": "piq.feature_extractors.clip.Bottleneck.forward",
    "بيق_فيتور_يكستراكتورس_كليب_بويلد_موديل": "piq.feature_extractors.clip.build_model",
    "بيق_فيتور_يكستراكتورس_كليب_ترانسفورمير": "piq.feature_extractors.clip.Transformer",
    "بيق_فيتور_يكستراكتورس_كليب_ترانسفورمير_فوروارد": "piq.feature_extractors.clip.Transformer.forward",
    "بيق_فيتور_يكستراكتورس_كليب_حمّل": "piq.feature_extractors.clip.load",
    "بيق_فيتور_يكستراكتورس_كليب_ريسيدوال_اتينتيون_بلوك": "piq.feature_extractors.clip.ResidualAttentionBlock",
    "بيق_فيتور_يكستراكتورس_كليب_ريسيدوال_اتينتيون_بلوك_اتينتيون": "piq.feature_extractors.clip.ResidualAttentionBlock.attention",
    "بيق_فيتور_يكستراكتورس_كليب_ريسيدوال_اتينتيون_بلوك_فوروارد": "piq.feature_extractors.clip.ResidualAttentionBlock.forward",
    "بيق_فيتور_يكستراكتورس_كليب_فيسيون_ترانسفورمير": "piq.feature_extractors.clip.VisionTransformer",
    "بيق_فيتور_يكستراكتورس_كليب_فيسيون_ترانسفورمير_فوروارد": "piq.feature_extractors.clip.VisionTransformer.forward",
    "بيق_فيتور_يكستراكتورس_كليب_كونفيرت_ويغتس": "piq.feature_extractors.clip.convert_weights",
    "بيق_فيتور_يكستراكتورس_كليب_كويك_GELU": "piq.feature_extractors.clip.QuickGELU",
    "بيق_فيتور_يكستراكتورس_كليب_كويك_GELU_فوروارد": "piq.feature_extractors.clip.QuickGELU.forward",
    "بيق_فيتور_يكستراكتورس_كليب_لير_نورم": "piq.feature_extractors.clip.LayerNorm",
    "بيق_فيتور_يكستراكتورس_كليب_لير_نورم_فوروارد": "piq.feature_extractors.clip.LayerNorm.forward",
    "بيق_فيتور_يكستراكتورس_كليب_موديفيد_ريس_نيت": "piq.feature_extractors.clip.ModifiedResNet",
    "بيق_فيتور_يكستراكتورس_كليب_موديفيد_ريس_نيت_فوروارد": "piq.feature_extractors.clip.ModifiedResNet.forward",
    "بيق_فيد_FID": "piq.fid.FID",
    "بيق_فيد_FID_كومبوت_متري": "piq.fid.FID.compute_metric",
    "بيق_فيف_VIF_لوس": "piq.vif.VIFLoss",
    "بيق_فيف_VIF_لوس_فوروارد": "piq.vif.VIFLoss.forward",
    "بيق_فيف_فيف_ب": "piq.vif.vif_p",
    "بيق_كليب_يقا_كليبيقا": "piq.clip_iqa.CLIPIQA",
    "بيق_كليب_يقا_كليبيقا_فوروارد": "piq.clip_iqa.CLIPIQA.forward",
    "بيق_كيد_KID": "piq.kid.KID",
    "بيق_كيد_KID_كومبوت_متري": "piq.kid.KID.compute_metric",
    "بيق_مس_سيم_مولتي_سكال_SSIM_لوس": "piq.ms_ssim.MultiScaleSSIMLoss",
    "بيق_مس_سيم_مولتي_سكال_SSIM_لوس_فوروارد": "piq.ms_ssim.MultiScaleSSIMLoss.forward",
    "بيق_مس_سيم_مولتي_سكال_سيم": "piq.ms_ssim.multi_scale_ssim",
    "بيق_مسيد_MSID": "piq.msid.MSID",
    "بيق_مسيد_MSID_كومبوت_متري": "piq.msid.MSID.compute_metric",
    "بيق_وتيلس_كومون_دونلود_تينسور": "piq.utils.common.download_tensor",
    "بيق_وتيلس_كومون_هل_شا_256_هاش": "piq.utils.common.is_sha256_hash",
    "بيق_يسك_IS": "piq.isc.IS",
    "بيق_يسك_IS_كومبوت_متري": "piq.isc.IS.compute_metric",
    "بيق_يسك_ينسيبتيون_سكور": "piq.isc.inception_score",
    "بيق_يو_سيم_ينفورماتيون_ويغتيد_SSIM_لوس": "piq.iw_ssim.InformationWeightedSSIMLoss",
    "بيق_يو_سيم_ينفورماتيون_ويغتيد_SSIM_لوس_فوروارد": "piq.iw_ssim.InformationWeightedSSIMLoss.forward",
    "بيق_يو_سيم_ينفورماتيون_ويغتيد_سيم": "piq.iw_ssim.information_weighted_ssim",
}

PIQ_CONSTS = {
    "بيق_بياب_بي_APP_موديل_فيتوريس": "piq.pieapp.PieAPPModel.FEATURES",
    "بيق_بيرسيبتوال_EPS": "piq.perceptual.EPS",
    "بيق_فونكتيونال_ليرس_L_2_بول_2_د_EPS": "piq.functional.layers.L2Pool2d.EPS",
    "بيق_فيتور_يكستراكتورس_فيد_ينسيبتيون_FID_ويغتس_URL": "piq.feature_extractors.fid_inception.FID_WEIGHTS_URL",
    "بيق_فيتور_يكستراكتورس_فيد_ينسيبتيون_ينسيبتيون_V_3_افتراضي_BLOCK_INDEX": "piq.feature_extractors.fid_inception.InceptionV3.DEFAULT_BLOCK_INDEX",
    "بيق_فيتور_يكستراكتورس_كليب_PIQ_CLIP_MODEL_PATH": "piq.feature_extractors.clip.PIQ_CLIP_MODEL_PATH",
    "بيق_فيتور_يكستراكتورس_كليب_وبينيقا_CLIP_MODEL_PATH": "piq.feature_extractors.clip.OPENIQA_CLIP_MODEL_PATH",
    "بيق_كليب_يقا_توكينس_URL": "piq.clip_iqa.TOKENS_URL",
    "بيق_مسيد_نورماليزاتيون": "piq.msid.NORMALIZATION",
    "بيق_مسيد_يبسيلون": "piq.msid.EPSILON",
    "بيق_وتيلس_كومون_PEP_440_فيرسيون_باتيرن": "piq.utils.common.PEP_440_VERSION_PATTERN",
}

IMPORT_MODULES = ['piq', 'piq.base', 'piq.brisque', 'piq.clip_iqa', 'piq.dss', 'piq.feature_extractors.clip', 'piq.feature_extractors.fid_inception', 'piq.fid', 'piq.fsim', 'piq.functional.base', 'piq.functional.colour_conversion', 'piq.functional.filters', 'piq.functional.layers', 'piq.functional.resize', 'piq.gmsd', 'piq.gs', 'piq.haarpsi', 'piq.isc', 'piq.iw_ssim', 'piq.kid', 'piq.mdsi', 'piq.ms_ssim', 'piq.msid', 'piq.perceptual', 'piq.pieapp', 'piq.pr', 'piq.psnr', 'piq.srsim', 'piq.ssim', 'piq.tv', 'piq.utils.common', 'piq.vif', 'piq.vsi']
IMPORT_CHECK = r"(?<![\w.])(?:piq)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

PIQ_HELP = [
    "# piq - مكتبة piq للغة APL",
]

_PIQ_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _piq_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in PIQ_CONSTS:
        return PIQ_CONSTS[word]
    if word in PIQ_FUNCS:
        return PIQ_FUNCS[word] + (open_paren or "")
    return match.group(0)


def PIQ_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _PIQ_TOKEN.sub(_piq_replace, text)
