"""
Comprehensive PlantVillage disease knowledge base covering all 38 standard classes.
Provides pathogen details, visual symptoms, causes, and prevention/management strategies.
"""

from __future__ import annotations

from typing import Dict, List, Tuple


def parse_plantvillage_label(raw_label: str) -> Tuple[str, str, bool]:
    """
    Parse a standard PlantVillage class name such as 'Tomato___Early_blight' or
    'Apple___healthy' into (plant_species, disease_name, is_healthy).
    """
    if "___" in raw_label:
        plant_raw, disease_raw = raw_label.split("___", 1)
    else:
        plant_raw, disease_raw = raw_label, "Unknown"

    plant = (
        plant_raw.replace(",_bell", " (Bell)")
        .replace("_(maize)", " (Maize)")
        .replace("_", " ")
        .strip()
    )
    disease_clean = disease_raw.replace("_", " ").strip()
    is_healthy = disease_clean.lower() == "healthy"
    if is_healthy:
        disease_clean = "Healthy Foliage"
    return plant, disease_clean, is_healthy


# Scientifically accurate catalog for all 38 PlantVillage classes
DISEASE_CATALOG: Dict[str, Dict[str, object]] = {
    "Apple___Apple_scab": {
        "pathogen": "Venturia inaequalis (Fungus)",
        "severity": "Moderate to High",
        "symptoms": "Olive-green to dark brown velvety lesions on leaves and fruit, causing leaf curling, premature defoliation, and corky scabbed fruit.",
        "causes": "Overwintered ascospores in fallen apple leaves germinate during cool, wet spring weather (13–24°C) with prolonged leaf wetness.",
        "prevention": [
            "Rake and destroy or compost fallen leaves after autumn leaf drop.",
            "Prune canopies to improve airflow and speed foliage drying.",
            "Plant scab-resistant cultivars and apply protective fungicides at green-tip stage when wet springs are forecast.",
        ],
    },
    "Apple___Black_rot": {
        "pathogen": "Botryosphaeria obtusa (Fungus)",
        "severity": "High",
        "symptoms": "Small purple specks enlarging into circular brown 'frogeye' leaf spots with purple borders; mummified black fruits and branch cankers.",
        "causes": "Fungal spores survive in mummified fruit, dead bark, and pruning stubs, spreading via rain splash during warm humid conditions.",
        "prevention": [
            "Remove mummified fruit and prune out dead wood and cankers during dormancy.",
            "Avoid mechanical injury to bark and control codling moth damage.",
            "Sanitize pruning tools between trees.",
        ],
    },
    "Apple___Cedar_apple_rust": {
        "pathogen": "Gymnosporangium juniperi-virginianae (Fungus)",
        "severity": "Moderate",
        "symptoms": "Bright yellow-orange spots on upper leaf surfaces that develop black fruiting dots and tubular projections underneath.",
        "causes": "Requires two hosts (apple/crabapple and eastern red cedar/juniper); orange gelatinous telial horns release basidiospores in spring rains.",
        "prevention": [
            "Remove nearby juniper galls or separate orchards from wild cedar hosts where feasible.",
            "Select rust-resistant apple varieties.",
            "Apply preventive bio-fungicides or labeled protectants between pink-bud and petal-fall stages.",
        ],
    },
    "Apple___healthy": {
        "pathogen": "None (Healthy Plant Tissue)",
        "severity": "None",
        "symptoms": "Uniform deep green lamina, intact leaf margins, and absence of necrotic lesions, chlorotic halos, or fungal sporulation.",
        "causes": "Balanced macro/micronutrient uptake, adequate irrigation, and effective canopy hygiene.",
        "prevention": [
            "Maintain regular orchard scouting every 7–10 days during growing season.",
            "Continue balanced NPK + calcium fertilization and drip irrigation.",
            "Keep orchard floor clean of fallen debris.",
        ],
    },
    "Blueberry___healthy": {
        "pathogen": "None (Healthy Plant Tissue)",
        "severity": "None",
        "symptoms": "Vibrant green waxy leaves with firm structure and zero spotting, scorch, or powdery coating.",
        "causes": "Optimal acidic soil pH (4.5–5.5), good root aeration, and low pathogen pressure.",
        "prevention": [
            "Monitor soil pH regularly and maintain pine bark mulch.",
            "Avoid overhead watering late in the day.",
            "Prune aged canes in winter to sustain airflow.",
        ],
    },
    "Cherry_(including_sour)___Powdery_mildew": {
        "pathogen": "Podosphaera clandestina (Fungus)",
        "severity": "Moderate",
        "symptoms": "White powdery mycelial patches on young leaves and shoots, accompanied by upward leaf curling and stunted shoot tips.",
        "causes": "High humidity combined with warm days (20–27°C) and shaded dense foliage favors airborne conidia germination.",
        "prevention": [
            "Prune dense canopy centers and remove infected water sprouts.",
            "Avoid excessive nitrogen fertilization that stimulates succulent susceptible growth.",
            "Use sulfur-based or potassium bicarbonate sprays at early symptom onset.",
        ],
    },
    "Cherry_(including_sour)___healthy": {
        "pathogen": "None (Healthy Plant Tissue)",
        "severity": "None",
        "symptoms": "Glossy green serrated leaves free of powdery mildew colonies, shot-hole lesions, or leaf curl.",
        "causes": "Well-drained soil, balanced sunlight penetration, and low fungal spore load.",
        "prevention": [
            "Maintain annual dormant pruning for light and airflow.",
            "Use drip irrigation instead of overhead sprinklers.",
            "Inspect new shoot tips weekly during warm spring weather.",
        ],
    },
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "pathogen": "Cercospora zeae-maydis (Fungus)",
        "severity": "High",
        "symptoms": "Narrow rectangular tan-to-gray lesions bounded sharply by parallel leaf veins, coalescing into large blighted areas.",
        "causes": "Survives in surface corn residue; warm humid conditions (>25°C and >90% RH for 12+ hours) trigger rapid spore spread.",
        "prevention": [
            "Rotate maize with non-host crops such as soybean or wheat.",
            "Incorporate or manage infected crop residue after harvest.",
            "Plant hybrids with strong Gray Leaf Spot genetic resistance.",
        ],
    },
    "Corn_(maize)___Common_rust_": {
        "pathogen": "Puccinia sorghi (Fungus)",
        "severity": "Moderate",
        "symptoms": "Cinnamon-brown elongated pustules (uredinia) scattered on both upper and lower leaf surfaces, turning dark brown-black late season.",
        "causes": "Windborne urediniospores travel long distances and germinate in cool-to-moderate temperatures (16–23°C) with high dew.",
        "prevention": [
            "Select maize hybrids rated tolerant/resistant to common rust.",
            "Plant early to avoid peak mid-summer airborne spore loads.",
            "Scout whorl stages closely in sweet corn and high-value seed fields.",
        ],
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "pathogen": "Exserohilum turcicum (Fungus)",
        "severity": "High",
        "symptoms": "Long elliptical cigar-shaped gray-green to tan lesions (2.5–15 cm) running parallel to leaf margins.",
        "causes": "Overwinters on corn debris; moderate temperatures (18–27°C) and prolonged heavy dew drive secondary infection cycles.",
        "prevention": [
            "Use resistant maize hybrids carrying Ht genes or polygenic resistance.",
            "Practice 1–2 year crop rotation away from maize.",
            "Apply targeted foliar fungicide around tasseling only when threshold lesions appear on ear-leaf minus two.",
        ],
    },
    "Corn_(maize)___healthy": {
        "pathogen": "None (Healthy Plant Tissue)",
        "severity": "None",
        "symptoms": "Broad upright green leaves with crisp parallel venation and no necrotic streaks or rust pustules.",
        "causes": "Strong hybrid genetics, balanced nitrogen/potassium fertility, and low foliar wetness duration.",
        "prevention": [
            "Maintain proper plant spacing for airflow.",
            "Rotate crops annually and test soil nutrients pre-planting.",
            "Scout lower leaves before tasseling for early signs of blight.",
        ],
    },
    "Grape___Black_rot": {
        "pathogen": "Guignardia bidwellii (Fungus)",
        "severity": "High",
        "symptoms": "Circular reddish-brown leaf lesions with dark margins and tiny black pycnidia dots; berries shrivel into hard black mummies.",
        "causes": "Overwinters in mummified berries and tendrils; warm spring rain (20–27°C) splashes spores onto emerging shoots.",
        "prevention": [
            "Remove all mummified clusters and infected canes during winter pruning.",
            "Train vines and remove basal leaves to maximize sun and airflow.",
            "Protect early shoots from bloom through 4 weeks post-bloom in wet climates.",
        ],
    },
    "Grape___Esca_(Black_Measles)": {
        "pathogen": "Phaeomoniella chlamydospora & Phaeoacremonium spp. (Fungal Complex)",
        "severity": "High",
        "symptoms": "Characteristic 'tiger-stripe' interveinal chlorosis and necrosis on leaves; dark spotting on berry skins and dark wood streaking inside trunks.",
        "causes": "Wood-colonizing fungi enter through large pruning wounds and disrupt vascular water transport, especially under heat stress.",
        "prevention": [
            "Prune during dry weather and protect large pruning cuts with wound sealants or Trichoderma biocontrol.",
            "Remove and burn severely declining cordons or dead vines.",
            "Minimize vine water stress during peak summer heat.",
        ],
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "pathogen": "Pseudocercospora vitis (Fungus)",
        "severity": "Moderate",
        "symptoms": "Irregular dark brown to purplish-black spots on mature lower leaves, often surrounded by faint yellowing and premature leaf drop.",
        "causes": "Favored by warm humid late-season conditions and dense unpruned canopies.",
        "prevention": [
            "Practice summer canopy management and shoot thinning.",
            "Collect and destroy fallen vineyard leaves.",
            "Avoid overhead irrigation late in the afternoon.",
        ],
    },
    "Grape___healthy": {
        "pathogen": "None (Healthy Plant Tissue)",
        "severity": "None",
        "symptoms": "Rich green lobed leaves with clean petioles and no tiger-striping, necrosis, or fungal fruiting bodies.",
        "causes": "Balanced vineyard canopy airflow, clean pruning practices, and healthy vascular vigor.",
        "prevention": [
            "Disinfect shears between blocks during pruning.",
            "Maintain weed-free under-vine strips to reduce humidity.",
            "Monitor moisture levels with drip scheduling.",
        ],
    },
    "Orange___Haunglongbing_(Citrus_greening)": {
        "pathogen": "Candidatus Liberibacter asiaticus (Phloem-limited Bacterium)",
        "severity": "Critical",
        "symptoms": "Asymmetrical blotchy mottling across leaf midribs, zinc-like yellowing, twig dieback, and small lopsided bitter green fruit.",
        "causes": "Transmitted by the Asian citrus psyllid (Diaphorina citri) or infected grafting material; blocks phloem nutrient flow.",
        "prevention": [
            "Use only certified disease-free nursery stock.",
            "Monitor and aggressively manage Asian citrus psyllid vectors.",
            "Remove confirmed infected trees promptly to protect surrounding groves and maintain foliar micronutrient support.",
        ],
    },
    "Peach___Bacterial_spot": {
        "pathogen": "Xanthomonas arboricola pv. pruni (Bacterium)",
        "severity": "High",
        "symptoms": "Small water-soaked angular spots turning purple-brown that drop out leaving 'shot-hole' perforations; sunken fruit lesions.",
        "causes": "Wind-driven rain splashes bacteria from overwintered twig cankers onto tender foliage, especially in sandy soils.",
        "prevention": [
            "Plant bacterial-spot-resistant peach cultivars.",
            "Install windbreaks to reduce sand blasting and leaf micro-wounds.",
            "Maintain balanced nitrogen levels and avoid overhead sprinkler irrigation.",
        ],
    },
    "Peach___healthy": {
        "pathogen": "None (Healthy Plant Tissue)",
        "severity": "None",
        "symptoms": "Long, vibrant green lanceolate leaves without shot-hole perforations or marginal yellowing.",
        "causes": "Good orchard wind protection, balanced nutrition, and low bacterial pressure.",
        "prevention": [
            "Prune dead twigs during dry winter weather.",
            "Provide drip irrigation and balanced potassium fertilization.",
            "Scout young leaves after spring rainstorms.",
        ],
    },
    "Pepper,_bell___Bacterial_spot": {
        "pathogen": "Xanthomonas campestris pv. vesicatoria (Bacterium)",
        "severity": "High",
        "symptoms": "Small water-soaked spots on lower leaves enlarging into dark brown lesions with yellow halos; raised scabby spots on bell peppers.",
        "causes": "Seedborne or residue-borne bacteria spread rapidly by rain splash, overhead watering, and handling wet foliage.",
        "prevention": [
            "Start with certified pathogen-free or hot-water-treated seeds.",
            "Rotate peppers out of Solanaceae beds for at least 3 years.",
            "Avoid working in fields while leaves are wet and use copper + mancozeb tank mixes where approved.",
        ],
    },
    "Pepper,_bell___healthy": {
        "pathogen": "None (Healthy Plant Tissue)",
        "severity": "None",
        "symptoms": "Smooth dark green ovate leaves free of water-soaked lesions, chlorotic halos, or defoliation.",
        "causes": "Clean transplant stock, drip irrigation, and sound crop rotation.",
        "prevention": [
            "Mulch soil to prevent rain splash onto lower leaves.",
            "Space plants adequately for rapid morning dew evaporation.",
            "Sanitize stakes and greenhouse benches between crops.",
        ],
    },
    "Potato___Early_blight": {
        "pathogen": "Alternaria solani (Fungus)",
        "severity": "Moderate to High",
        "symptoms": "Dark brown circular lesions displaying distinct concentric 'target-board' rings on older lower leaves, often bordered by yellow chlorosis.",
        "causes": "Overwinters in soil debris; alternating wet/dry periods and warm temperatures (24–29°C) on stressed or maturing plants.",
        "prevention": [
            "Maintain optimal nitrogen and potassium nutrition to delay premature senescence.",
            "Rotate potatoes with non-solanaceous crops for 2–3 years.",
            "Irrigate at soil level early in the day and remove volunteer potato/tomato plants.",
        ],
    },
    "Potato___Late_blight": {
        "pathogen": "Phytophthora infestans (Oomycete)",
        "severity": "Critical",
        "symptoms": "Irregular pale-green to dark water-soaked lesions expanding rapidly across leaves with white downy sporulation on undersides in humid weather.",
        "causes": "Cool wet conditions (10–22°C, >90% RH) enable rapid sporangia germination from infected seed tubers or cull piles.",
        "prevention": [
            "Plant certified disease-free seed tubers and destroy cull piles before emergence.",
            "Monitor local blight forecasting alerts and apply preventive oomycete-specific protectants before wet fronts.",
            "Hill soil well over tubers and destroy infected foliage promptly to protect harvest.",
        ],
    },
    "Potato___healthy": {
        "pathogen": "None (Healthy Plant Tissue)",
        "severity": "None",
        "symptoms": "Lush compound green leaflets with uniform turgor and no concentric rings or water-soaked blotches.",
        "causes": "Certified clean seed tubers, well-drained ridges, and balanced nutrition.",
        "prevention": [
            "Use drip or furrow irrigation in morning hours.",
            "Follow a strict 3-year crop rotation.",
            "Inspect lower canopy regularly during cool, damp weather.",
        ],
    },
    "Raspberry___healthy": {
        "pathogen": "None (Healthy Plant Tissue)",
        "severity": "None",
        "symptoms": "Clean compound green leaves free of mosaic mottling, cane blight spotting, or rust pustules.",
        "causes": "Virus-indexed planting stock, well-drained soil, and proper trellis spacing.",
        "prevention": [
            "Prune spent floricanes promptly after harvest.",
            "Control aphid vectors and keep rows narrow for airflow.",
            "Avoid waterlogging around root crowns.",
        ],
    },
    "Soybean___healthy": {
        "pathogen": "None (Healthy Plant Tissue)",
        "severity": "None",
        "symptoms": "Uniform trifoliate green leaves without frogeye spots, rust pustules, or interveinal chlorosis.",
        "causes": "Healthy soil microbiome (Rhizobium nodulation), balanced phosphorus/potassium, and clean field hygiene.",
        "prevention": [
            "Rotate soybeans with corn or small grains.",
            "Scout pod-fill stages for foliar diseases and insect defoliators.",
            "Ensure good field drainage.",
        ],
    },
    "Squash___Powdery_mildew": {
        "pathogen": "Podosphaera xanthii / Erysiphe cichoracearum (Fungi)",
        "severity": "Moderate to High",
        "symptoms": "Talcum-like white powdery colonies on upper and lower leaf surfaces, leading to yellowing, leaf desiccation, and sunburned fruit.",
        "causes": "High canopy humidity without needing free standing water; spores spread easily by wind in warm dry-day/humid-night cycles.",
        "prevention": [
            "Grow powdery-mildew-resistant cucurbit varieties.",
            "Provide generous plant spacing and control weeds around beds.",
            "Apply sulfur, horticultural oil, or potassium bicarbonate sprays at first white spots.",
        ],
    },
    "Strawberry___Leaf_scorch": {
        "pathogen": "Diplocarpon earliana (Fungus)",
        "severity": "Moderate",
        "symptoms": "Numerous small dark purple irregular blotches on upper leaf surfaces that coalesce, turning entire leaves reddish-brown and dry ('scorched').",
        "causes": "Overwinters on living and dead strawberry leaves; rain splash spreads spores during moderate spring and autumn temperatures.",
        "prevention": [
            "Plant resistant cultivars from certified disease-free runners.",
            "Renovate beds after harvest and remove older infected foliage.",
            "Use drip irrigation and straw mulch to limit splash.",
        ],
    },
    "Strawberry___healthy": {
        "pathogen": "None (Healthy Plant Tissue)",
        "severity": "None",
        "symptoms": "Crisp trifoliate green leaves with clean serrated edges and zero purple blotching or powdery film.",
        "causes": "Clean runner stock, straw mulching, and proper bed drainage.",
        "prevention": [
            "Replace beds every 3–4 years with fresh disease-free crowns.",
            "Irrigate early morning at root zone.",
            "Remove dead runners and senescent leaves periodically.",
        ],
    },
    "Tomato___Bacterial_spot": {
        "pathogen": "Xanthomonas perforans / X. euvesicatoria (Bacteria)",
        "severity": "High",
        "symptoms": "Small dark greasy water-soaked spots (<3 mm) on leaves that turn necrotic with yellow halos and cause ragged leaf drop.",
        "causes": "Seedborne or debris-borne bacteria dispersed by splashing rain, overhead watering, and pruning wet plants.",
        "prevention": [
            "Use pathogen-free seed and inspect transplants carefully.",
            "Stake, mulch, and drip-irrigate plants to minimize soil splash.",
            "Rotate out of tomatoes and peppers for 2–3 seasons.",
        ],
    },
    "Tomato___Early_blight": {
        "pathogen": "Alternaria linariae / A. solani (Fungus)",
        "severity": "Moderate to High",
        "symptoms": "Dark brown lesions with concentric target rings appearing first on oldest lower leaves, surrounded by bright yellow halos.",
        "causes": "Warm humid weather, heavy dew, and nutrient stress accelerate spread from soil-borne spores.",
        "prevention": [
            "Mulch beneath plants and prune bottom 20–30 cm of foliage once established.",
            "Maintain steady nitrogen/potassium fertility and drip irrigation.",
            "Rotate crops and remove plant debris completely at season end.",
        ],
    },
    "Tomato___Late_blight": {
        "pathogen": "Phytophthora infestans (Oomycete)",
        "severity": "Critical",
        "symptoms": "Large irregular olive-to-black water-soaked blotches on leaves and stems, often showing white fuzzy spore rings in damp mornings.",
        "causes": "Cool wet weather (10–21°C, high humidity) promotes explosive airborne sporangia spread.",
        "prevention": [
            "Provide wide spacing and stake plants for rapid drying.",
            "Avoid overhead watering and remove infected plants immediately to halt spread.",
            "Use resistant tomato hybrids and preventive protectants when blight risk is high.",
        ],
    },
    "Tomato___Leaf_Mold": {
        "pathogen": "Passalora fulva (formerly Fulvia fulva, Fungus)",
        "severity": "Moderate to High",
        "symptoms": "Pale yellow-green patches on upper leaf surfaces paired with velvety olive-green to purple mold growth directly underneath.",
        "causes": "Relative humidity above 85% in greenhouses, high tunnels, or dense outdoor canopies.",
        "prevention": [
            "Ventilate greenhouses and use horizontal airflow fans to keep RH below 80%.",
            "Space plants generously and prune lower suckers.",
            "Select Cf-gene Leaf Mold-resistant varieties.",
        ],
    },
    "Tomato___Septoria_leaf_spot": {
        "pathogen": "Septoria lycopersici (Fungus)",
        "severity": "Moderate to High",
        "symptoms": "Numerous small circular spots (2–3 mm) with dark brown borders and tan-gray centers dotted with tiny black pycnidia specks.",
        "causes": "Splashing rain or watering transfers overwintered spores from soil/weeds onto lower leaves during warm wet weather.",
        "prevention": [
            "Apply thick organic or plastic mulch to block soil splash.",
            "Remove lower infected leaves promptly and clean tools.",
            "Control solanaceous weeds (e.g., horsenettle, nightshade) and rotate crops.",
        ],
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "pathogen": "Tetranychus urticae (Arachnid Pest)",
        "severity": "Moderate to High",
        "symptoms": "Fine yellow-white stippling across upper leaf surfaces, bronzing, and delicate silken webbing on leaf undersides in severe outbreaks.",
        "causes": "Hot, dry, dusty conditions accelerate mite reproduction and suppress natural predatory mites.",
        "prevention": [
            "Keep plants well-hydrated and reduce field dust.",
            "Conserve predatory mites (Phytoseiulus persimilis) by avoiding broad-spectrum pyrethroids.",
            "Apply insecticidal soap or horticultural neem/oil thoroughly to leaf undersides.",
        ],
    },
    "Tomato___Target_Spot": {
        "pathogen": "Corynespora cassiicola (Fungus)",
        "severity": "Moderate",
        "symptoms": "Small pinpoint necrotic spots expanding into light brown circular lesions with concentric rings and faint yellow halos.",
        "causes": "Warm humid conditions (20–30°C) with frequent leaf wetness in dense canopies.",
        "prevention": [
            "Improve canopy ventilation via trellising and selective leaf pruning.",
            "Avoid overhead irrigation and remove crop residues.",
            "Rotate tomatoes with non-host crops.",
        ],
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "pathogen": "Tomato yellow leaf curl virus (Begomovirus)",
        "severity": "Critical",
        "symptoms": "Severe upward cupping and curling of young leaves, interveinal yellowing, stunted bushy growth, and sharp blossom drop.",
        "causes": "Persistently transmitted by silverleaf whiteflies (Bemisia tabaci) feeding on young foliage.",
        "prevention": [
            "Plant TYLCV-resistant tomato varieties (Ty-1/Ty-3).",
            "Control whitefly vectors early using reflective mulches, insect netting, and yellow sticky traps.",
            "Rogue out infected plants early and eliminate nearby weed reservoirs.",
        ],
    },
    "Tomato___Tomato_mosaic_virus": {
        "pathogen": "Tomato mosaic virus (Tobamovirus)",
        "severity": "High",
        "symptoms": "Light and dark green mottled mosaic patterns on leaves, fern-like leaf distortion, and uneven fruit ripening.",
        "causes": "Extremely stable mechanically transmitted virus spread via hands, pruning tools, clothing, and contaminated seed coats.",
        "prevention": [
            "Use certified virus-free resistant seed (Tm-2²).",
            "Wash hands thoroughly with soap/milk and sanitize tools with 10% trisodium phosphate or bleach solution.",
            "Do not use tobacco products before handling tomato plants.",
        ],
    },
    "Tomato___healthy": {
        "pathogen": "None (Healthy Plant Tissue)",
        "severity": "None",
        "symptoms": "Deep green compound foliage with firm leaflets and no stippling, mosaic mottling, concentric spots, or curling.",
        "causes": "Clean transplant health, balanced calcium/nitrogen nutrition, mulching, and drip watering.",
        "prevention": [
            "Keep lower stems pruned 25 cm above soil line.",
            "Water consistently at the root zone in morning hours.",
            "Inspect leaf undersides weekly for mites, whiteflies, or mold.",
        ],
    },
}


def get_disease_info(raw_label: str) -> Dict[str, object]:
    """Return structured disease knowledge for any PlantVillage class label."""
    plant, disease, is_healthy = parse_plantvillage_label(raw_label)
    entry = DISEASE_CATALOG.get(raw_label)
    if entry is None:
        return {
            "raw_label": raw_label,
            "plant": plant,
            "disease": disease,
            "is_healthy": is_healthy,
            "pathogen": "None (Healthy)" if is_healthy else "Fungal / Bacterial / Viral Pathogen",
            "severity": "None" if is_healthy else "Moderate",
            "symptoms": (
                "Healthy green foliage with no visible lesions."
                if is_healthy
                else f"Visual stress or lesion patterns associated with {disease} on {plant}."
            ),
            "causes": (
                "Optimal growing conditions."
                if is_healthy
                else "Environmental humidity, spore dispersal, or vector transmission."
            ),
            "prevention": [
                "Inspect foliage regularly and remove severely affected leaves.",
                "Use drip irrigation and maintain balanced plant spacing.",
                "Practice multi-season crop rotation.",
            ],
        }
    return {
        "raw_label": raw_label,
        "plant": plant,
        "disease": disease,
        "is_healthy": is_healthy,
        **entry,
    }


def list_all_catalog_entries() -> List[Dict[str, object]]:
    """Return sorted list of all catalog entries for the Disease Information explorer."""
    return [get_disease_info(key) for key in sorted(DISEASE_CATALOG.keys())]
