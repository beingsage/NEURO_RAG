# Corrected episodic-memory evaluation

- Run: `20261223T091903_062506Z`
- Git revision: `2739c987654413805c3fe3b7b50c1a6c42e672c6`
- Seeds: `[0, 1, 2, 3, 4]`
- Independent synthetic test candidates per seed: `96`
- Test source groups per seed: `12`
- Train / development / test are generated from distinct source namespaces and independent seeds.
- Each test group contains hard distractors sharing its source entity and relation.
- All methods use graph-only query cues, the same test episode IDs, and the same candidate count.
- The CA1 readout is trained on train episodes only; dev/test episodes are stored but withheld from CA1 supervision.
- Synthetic results are diagnostics, not external benchmark evidence.

## Matched retrieval results

| Condition | Recall@1 mean | Source-group hierarchical 95% CI | Across-seed 95% CI | Mean target margin | Mean rank | Mean latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `graph_only_ec` | 0.012 | [0.008512362637362637, 0.01767365529207635] | [0.010416666666666666, 0.01364010989010989] | -0.003 | 48.09 | 394.720 |
| `graph_cue_nearest_neighbor` | 1.000 | [1.0, 1.0] | [1.0, 1.0] | 0.198 | 1.00 | 0.126 |
| `graph_only_read_only_dg` | 0.012 | [0.008793859649122807, 0.017719298245614037] | [0.010416666666666666, 0.014038461538461538] | -0.003 | 48.00 | 440.015 |
| `hebbian_associative_baseline` | 0.010 | [0.01023351648351648, 0.010576923076923076] | [0.010416666666666666, 0.010416666666666668] | -0.000 | 48.50 | 1.788 |
| `no_ca3_recurrence` | 0.018 | [0.009964084800188282, 0.027720558483694042] | [0.013717178496595076, 0.023253559874418312] | -0.008 | 44.46 | 100.695 |
| `hebbian_baseline_no_ca3_recurrence` | 0.010 | [0.009699635829118185, 0.011048530592335971] | [0.010416666666666664, 0.010416666666666666] | -0.001 | 48.43 | 1.573 |
| `count_preserving_timing_shuffle` | 0.015 | [0.009482926916475974, 0.022296275097437562] | [0.012452603076803844, 0.017297940707383434] | -0.006 | 46.73 | 501.340 |
| `hebbian_baseline_timing_shuffle` | 0.010 | [0.010044546007762372, 0.010732714138286895] | [0.010416666666666664, 0.01041666666666667] | -0.000 | 48.50 | 2.520 |
| `masked_graph_replay` | 0.012 | [0.007587719298245614, 0.019135020711500975] | [0.010671296296296295, 0.01356603313840156] | -0.005 | 48.23 | 357.576 |
| `hebbian_baseline_masked_graph_replay` | 0.010 | [0.010231481481481479, 0.01057748538011696] | [0.010416666666666666, 0.01041666666666667] | -0.000 | 48.50 | 1.315 |

Each seed selects between CA3 assembly Jaccard and CA1 reconstructed-feature cosine using development mean reciprocal rank only. The selected scoring mode is then frozen for the corresponding test evaluation and reused for the matched DG and ablation comparisons.

## Retrieval-stage diagnostics

| Condition | CA3 MRR | CA3 target margin | CA1 MRR | CA1 target margin | CA1 top-10 score spread |
|---|---:|---:|---:|---:|---:|
| `graph_only_ec` | 0.056 [0.051684693407890545, 0.06314500242491516] | -0.003 | 0.053 [0.05161961726954024, 0.05408432941022398] | -0.000 | 0.000001 |
| `graph_only_read_only_dg` | 0.057 [0.05216206758103464, 0.06351375947801303] | -0.003 | 0.053 [0.050635383525577046, 0.05408432941022398] | -0.000 | 0.000002 |
| `no_ca3_recurrence` | 0.071 [0.05431535484010718, 0.09048272463951025] | -0.013 | 0.069 [0.052136606068764225, 0.08617280502478754] | -0.000 | 0.000128 |
| `count_preserving_timing_shuffle` | 0.061 [0.053039677791313564, 0.07347948851202982] | -0.006 | 0.054 [0.04924643030771424, 0.06138477324532257] | -0.000 | 0.000028 |
| `masked_graph_replay` | 0.056 [0.05088087497665717, 0.06250860685512576] | -0.005 | 0.053 [0.050387887860883315, 0.058724779359860736] | -0.000 | 0.000011 |

## Cost and controls

Read-only DG retrieval is compared with EC-only retrieval on the same standard memory state; DG dictionary arrays are checked before and after the read-only condition. The timing-shuffle condition permutes relation delays and input-bridge axonal delays within pathway while preserving their value multisets and spike counts. The recurrence control sets CA3 recurrent scale to zero. The opt-in masked graph replay condition records its replay presentations and direct weight-update events.

| Condition | Storage / fit seconds | Replay presentations | Replay weight updates | Synaptic/associator parameter update events |
|---|---:|---:|---:|---:|
| `count_preserving_timing_shuffle` | 340.307 | 0 | 0 | 431157 |
| `hebbian_associative_baseline` | 0.837 | 0 | 0 | 520458 |
| `hebbian_baseline_masked_graph_replay` | 0.653 | 0 | 0 | 620149 |
| `hebbian_baseline_no_ca3_recurrence` | 0.850 | 0 | 0 | 519220 |
| `hebbian_baseline_timing_shuffle` | 0.752 | 0 | 0 | 520248 |
| `masked_graph_replay` | 414.796 | 160 | 129 | 443266 |
| `no_ca3_recurrence` | 94.171 | 0 | 0 | 44740 |
| `standard_ec_only` | 285.086 | 0 | 0 | 442532 |

The simple associative baseline is a one-shot Hebbian matrix with `160` full-episode writes per seed. It uses the same SQL/graph/text encoder features, candidate episode IDs, and graph-only query mask; each condition-specific baseline is scored against that condition's stored CA3 assemblies. The masked-replay baseline also receives the same additional graph-only cue presentation. These controls match encoded presentations and candidate sets, not simulator FLOPs or wall-clock compute.

## Reproducibility and interpretation

- Source SHA-256 values are in `manifest.json`; generated split SHA-256 values are in `summary.json`.
- Per-query rows, including source-group IDs and latency/operation counters, are in `per_query.jsonl`.
- `primary_comparison.png` and `interference.png` are generated from this run only.
- Query intervals resample queries; hierarchical intervals resample source groups within seed; seed intervals resample seed-level means.
- This run uses 5 seeds and synthetic source groups. Confidence intervals are exploratory; do not treat them as external generalization or proof of a timing/recurrent mechanism.
## Paired comparisons

| Comparison | Metric | Mean paired difference | Query-bootstrap 95% CI | Source-group 95% CI |
|---|---|---:|---|---|
| `ec_only_minus_associative` | `expected_recall_at_1` | 0.00155678 | [-0.0015362926547137072, 0.006838996529786004] | [-0.0018362312030075188, 0.007390278581068057] |
| `ec_only_minus_associative` | `expected_reciprocal_rank` | 0.00243803 | [-0.0018032952412912735, 0.008029205132115948] | [-0.0022237713336054786, 0.009884619487179386] |
| `ec_only_minus_associative` | `expected_rank` | -0.408333 | [-1.19796875, 0.23755208333333352] | [-1.7020833333333334, 0.33958333333333335] |
| `ec_only_minus_associative` | `target_margin` | -0.00296095 | [-0.003603174225065674, -0.0023401556517111772] | [-0.007164845805653221, 0.0] |
| `ec_only_minus_associative` | `query_latency_ms` | 392.932 | [375.950326887419, 410.0123505910099] | [277.02610795132244, 538.2733930980834] |
| `ec_only_minus_nearest_neighbor` | `expected_recall_at_1` | -0.988027 | [-0.9911061785950253, -0.9830919173057846] | [-0.9914694247638328, -0.9826643652400234] |
| `ec_only_minus_nearest_neighbor` | `expected_reciprocal_rank` | -0.94395 | [-0.9478890567719719, -0.9383885427168257] | [-0.948238704489833, -0.9370765571260486] |
| `ec_only_minus_nearest_neighbor` | `expected_rank` | 47.0917 | [46.6, 47.538593750000004] | [46.36875, 47.52916666666667] |
| `ec_only_minus_nearest_neighbor` | `target_margin` | -0.200676 | [-0.20519078752955075, -0.19620155191568917] | [-0.20808643297360876, -0.19274157623829324] |
| `ec_only_minus_nearest_neighbor` | `query_latency_ms` | 394.594 | [377.17183201764783, 411.9010136660763] | [278.4999219822203, 539.604994915423] |
| `read_only_dg_minus_ec_only` | `expected_recall_at_1` | 0.000206044 | [9.157509157509159e-05, 0.00034340659340659343] | [0.0, 0.0008241758241758243] |
| `read_only_dg_minus_ec_only` | `expected_reciprocal_rank` | 0.000459505 | [0.00020422434062412255, 0.000767117679469365] | [0.0, 0.0018890751507731338] |
| `read_only_dg_minus_ec_only` | `expected_rank` | -0.09375 | [-0.15625, -0.041666666666666664] | [-0.375, 0.0] |
| `read_only_dg_minus_ec_only` | `target_margin` | 0.000183769 | [-2.1239657210400895e-05, 0.00041278812056737534] | [-0.0003370641252955031, 0.0011774388667257676] |
| `read_only_dg_minus_ec_only` | `query_latency_ms` | 45.295 | [26.740573947895143, 64.89475265402622] | [-6.590606682152043, 110.43971791306113] |
| `read_only_dg_minus_ec_only` | `ca3_expected_recall_at_1` | 0.000206044 | [9.157509157509159e-05, 0.00034340659340659343] | [0.0, 0.0008241758241758242] |
| `read_only_dg_minus_ec_only` | `ca3_expected_reciprocal_rank` | 0.000459505 | [0.00020422434062412255, 0.0007658412773404596] | [0.0, 0.0018890751507731336] |
| `read_only_dg_minus_ec_only` | `ca3_target_margin` | 0.000183769 | [-1.756889036643025e-05, 0.00041555851063830053] | [-0.00034262799202127255, 0.001142347259160757] |
| `read_only_dg_minus_ec_only` | `ca3_cue_expected_recall_at_1` | 0.000206044 | [9.157509157509159e-05, 0.00034340659340659343] | [0.0, 0.0008470695970695971] |
| `read_only_dg_minus_ec_only` | `ca3_cue_expected_reciprocal_rank` | 0.000459505 | [0.00020422434062412255, 0.0007658412773404596] | [0.0, 0.0017869629804610724] |
| `read_only_dg_minus_ec_only` | `ca3_cue_target_margin` | 9.82815e-05 | [-2.767478813559296e-05, 0.00024601282956685503] | [-0.0002507062146892615, 0.0007285928672316368] |
| `read_only_dg_minus_ec_only` | `ca3_early_expected_recall_at_1` | -2.28938e-05 | [-0.00013736263736263736, 9.157509157509159e-05] | [-0.00018315018315018318, 0.00011446886446886447] |
| `read_only_dg_minus_ec_only` | `ca3_early_expected_reciprocal_rank` | -5.10561e-05 | [-0.00030633651093618387, 0.00020422434062412255] | [-0.0004084486812482451, 0.0002552804257801532] |
| `read_only_dg_minus_ec_only` | `ca3_early_post_cue_target_margin` | -0.000291314 | [-0.00039431791431261676, -0.0001930320150659123] | [-0.000635593220338978, 0.0] |
| `read_only_dg_minus_ec_only` | `ca3_late_expected_recall_at_1` | 0.00147569 | [-0.0008034939236111109, 0.0057948133680555585] | [-0.0009765625, 0.00772623697916667] |
| `read_only_dg_minus_ec_only` | `ca3_late_expected_reciprocal_rank` | 0.00130975 | [-0.0009502129410548554, 0.005414494493779102] | [-0.0011024188010603437, 0.0073267233049694475] |
| `read_only_dg_minus_ec_only` | `ca3_late_post_cue_target_margin` | -4.86054e-05 | [-6.802166075571617e-05, -2.9763321355409334e-05] | [-0.00010874480835299392, 0.0] |
| `read_only_dg_minus_ec_only` | `dg_expected_recall_at_1` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `read_only_dg_minus_ec_only` | `dg_expected_reciprocal_rank` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `read_only_dg_minus_ec_only` | `dg_target_margin` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `read_only_dg_minus_ec_only` | `ca1_expected_recall_at_1` | -0.000350877 | [-0.0005482456140350877, -0.00019736842105263155] | [-0.0011622807017543858, 0.0] |
| `read_only_dg_minus_ec_only` | `ca1_expected_reciprocal_rank` | -0.000347222 | [-0.0005208333333333329, -0.00019531249999999982] | [-0.0011284722222222212, 0.0] |
| `read_only_dg_minus_ec_only` | `ca1_target_margin` | -2.66505e-07 | [-6.637522784262139e-07, 1.2244421520418494e-07] | [-1.1024654867181882e-06, 2.1624651641269487e-07] |
| `read_only_dg_minus_ec_only` | `ca1_top_score_spread` | 1.54627e-07 | [-1.8915902805785704e-07, 5.168473612829061e-07] | [-2.8599680399733184e-07, 8.812480231585111e-07] |
| `no_ca3_recurrence_minus_ec_only` | `expected_recall_at_1` | 0.00620844 | [5.958638700295899e-05, 0.013221288779869233] | [-0.002092397591915387, 0.015415805880470628] |
| `no_ca3_recurrence_minus_ec_only` | `expected_reciprocal_rank` | 0.0140022 | [0.004855523237185635, 0.02422829452943044] | [-0.0022320835098904174, 0.03172773335905209] |
| `no_ca3_recurrence_minus_ec_only` | `expected_rank` | -3.63229 | [-4.986536458333333, -2.3279947916666663] | [-6.759791666666667, -0.5915364583333329] |
| `no_ca3_recurrence_minus_ec_only` | `target_margin` | -0.00522368 | [-0.0060508383582488, -0.004390923845775131] | [-0.009792742729707298, -0.0012927465701764022] |
| `no_ca3_recurrence_minus_ec_only` | `query_latency_ms` | -294.025 | [-308.70072239693013, -280.02495510111396] | [-403.26079671627417, -203.34238199108472] |
| `no_ca3_recurrence_minus_ec_only` | `ca3_expected_recall_at_1` | 0.00620844 | [0.00013629599927989414, 0.013487905880617315] | [-0.00251459109514753, 0.01546369453847344] |
| `no_ca3_recurrence_minus_ec_only` | `ca3_expected_reciprocal_rank` | 0.0151706 | [0.006007864007160271, 0.025388667854371577] | [-0.0010793252715295316, 0.03260555097301835] |
| `no_ca3_recurrence_minus_ec_only` | `ca3_target_margin` | -0.00988459 | [-0.01091157577378199, -0.008837824376541781] | [-0.01760344797127145, -0.0037138925827423113] |
| `no_ca3_recurrence_minus_ec_only` | `ca3_cue_expected_recall_at_1` | 0.0062523 | [-5.8545309257442133e-05, 0.013186419704647599] | [-0.0021394276168211004, 0.015974355449882557] |
| `no_ca3_recurrence_minus_ec_only` | `ca3_cue_expected_reciprocal_rank` | 0.015214 | [0.005822825104010169, 0.02578099879562248] | [-0.0017918036429932119, 0.03319100740107911] |
| `no_ca3_recurrence_minus_ec_only` | `ca3_cue_target_margin` | -0.0109687 | [-0.011890097972588939, -0.010045697121467403] | [-0.01778532068704367, -0.005605091147398529] |
| `no_ca3_recurrence_minus_ec_only` | `ca3_early_expected_recall_at_1` | 0.00503512 | [-0.0012438033531139774, 0.01216465924687692] | [-0.003505589236756289, 0.015030656663898228] |
| `no_ca3_recurrence_minus_ec_only` | `ca3_early_expected_reciprocal_rank` | 0.0112366 | [0.001116532359856454, 0.02129856701466284] | [-0.00563827188687296, 0.029440264916691335] |
| `no_ca3_recurrence_minus_ec_only` | `ca3_early_post_cue_target_margin` | -0.0112286 | [-0.012067205790971341, -0.010454576824583938] | [-0.017512003019514222, -0.005556065182113239] |
| `no_ca3_recurrence_minus_ec_only` | `ca3_late_expected_recall_at_1` | -0.00108507 | [-0.003207573784722223, 0.0008985460069444449] | [-0.005212890624999999, 0.002921766493055558] |
| `no_ca3_recurrence_minus_ec_only` | `ca3_late_expected_reciprocal_rank` | -0.00373842 | [-0.008297075964536644, 0.0005245452512562311] | [-0.011568555576413213, 0.0036534403765828174] |
| `no_ca3_recurrence_minus_ec_only` | `ca3_late_post_cue_target_margin` | -7.86561e-05 | [-0.00013019479653688724, -2.622047904138519e-05] | [-0.00035599164244096566, 0.00021273521728844277] |
| `no_ca3_recurrence_minus_ec_only` | `dg_expected_recall_at_1` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `no_ca3_recurrence_minus_ec_only` | `dg_expected_reciprocal_rank` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `no_ca3_recurrence_minus_ec_only` | `dg_target_margin` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `no_ca3_recurrence_minus_ec_only` | `ca1_expected_recall_at_1` | 0.00899147 | [0.0010140249867548563, 0.01862983313907285] | [-0.0005675097950330481, 0.020533701917675635] |
| `no_ca3_recurrence_minus_ec_only` | `ca1_expected_reciprocal_rank` | 0.0159839 | [0.005077170728320559, 0.027659951223696994] | [-0.00112837681027745, 0.03457385339164179] |
| `no_ca3_recurrence_minus_ec_only` | `ca1_target_margin` | -0.000157377 | [-0.00016930710649109412, -0.00014527197876259862] | [-0.00021343093934153456, -9.834242870740874e-05] |
| `no_ca3_recurrence_minus_ec_only` | `ca1_top_score_spread` | 0.000126547 | [0.00011564482543248783, 0.00013733310779497442] | [5.881096528287934e-05, 0.00017833035536900813] |
| `timing_shuffle_minus_ec_only` | `expected_recall_at_1` | 0.00300109 | [-0.0009213781814780905, 0.008488902487888462] | [-0.0010437772748659558, 0.009884042959749229] |
| `timing_shuffle_minus_ec_only` | `expected_reciprocal_rank` | 0.00539616 | [-0.0004443421802321308, 0.012109336184677022] | [-0.0014179476207299, 0.014951018601054836] |
| `timing_shuffle_minus_ec_only` | `expected_rank` | -1.3625 | [-2.1416666666666666, -0.6561979166666665] | [-3.6646354166666666, -0.08125] |
| `timing_shuffle_minus_ec_only` | `target_margin` | -0.00281102 | [-0.0035774970449172533, -0.0020445016991725755] | [-0.007372238844562645, 0.0007565011820331043] |
| `timing_shuffle_minus_ec_only` | `query_latency_ms` | 106.62 | [83.58320248364724, 129.14426173816906] | [-43.1381124869713, 253.39330133940032] |
| `timing_shuffle_minus_ec_only` | `ca3_expected_recall_at_1` | 0.00300109 | [-0.0009128637296588169, 0.008365440204942967] | [-0.0010425025405339037, 0.009126142209296072] |
| `timing_shuffle_minus_ec_only` | `ca3_expected_reciprocal_rank` | 0.00539616 | [-0.0006723331747757783, 0.012270473993207073] | [-0.0013615611096286346, 0.015136296946964457] |
| `timing_shuffle_minus_ec_only` | `ca3_target_margin` | -0.00281102 | [-0.003594119385342787, -0.0020509659426713946] | [-0.0073785876551418425, 0.0007249649083924355] |
| `timing_shuffle_minus_ec_only` | `ca3_cue_expected_recall_at_1` | 0.00289789 | [-0.0010432088375312877, 0.008394461566252308] | [-0.0011381349597115095, 0.00907933393108888] |
| `timing_shuffle_minus_ec_only` | `ca3_cue_expected_reciprocal_rank` | 0.00501326 | [-0.0009355928789134479, 0.012017666672156545] | [-0.0015928493947771954, 0.014341722460296767] |
| `timing_shuffle_minus_ec_only` | `ca3_cue_target_margin` | -0.00184204 | [-0.0023169726930320138, -0.0013665254237288154] | [-0.0046657691854990625, 0.00042119821092278945] |
| `timing_shuffle_minus_ec_only` | `ca3_early_expected_recall_at_1` | 0.00027963 | [-0.003668686504091883, 0.005821244317392489] | [-0.00413388208154075, 0.006283820161069585] |
| `timing_shuffle_minus_ec_only` | `ca3_early_expected_reciprocal_rank` | 0.000499074 | [-0.005594288075296645, 0.007119339636220589] | [-0.006944699113721914, 0.008937944335733704] |
| `timing_shuffle_minus_ec_only` | `ca3_early_post_cue_target_margin` | -0.00259828 | [-0.002971398305084741, -0.002241628413370993] | [-0.005469809322033896, 9.601577212806419e-05] |
| `timing_shuffle_minus_ec_only` | `ca3_late_expected_recall_at_1` | -0.00108507 | [-0.0035027718592171714, 0.0016247336647727288] | [-0.00437558199179293, 0.0025512054135101024] |
| `timing_shuffle_minus_ec_only` | `ca3_late_expected_reciprocal_rank` | -0.0010132 | [-0.005900957768419851, 0.004638477110380129] | [-0.007483379762621117, 0.006179843846067766] |
| `timing_shuffle_minus_ec_only` | `ca3_late_post_cue_target_margin` | -7.64184e-05 | [-0.00010046399658495063, -5.204759383612598e-05] | [-0.00021741171597805097, 4.445137733234961e-05] |
| `timing_shuffle_minus_ec_only` | `dg_expected_recall_at_1` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `timing_shuffle_minus_ec_only` | `dg_expected_reciprocal_rank` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `timing_shuffle_minus_ec_only` | `dg_target_margin` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `timing_shuffle_minus_ec_only` | `ca1_expected_recall_at_1` | 0.000696272 | [-0.0028214412144869166, 0.006008315705310539] | [-0.003290125400956897, 0.006180765011954441] |
| `timing_shuffle_minus_ec_only` | `ca1_expected_reciprocal_rank` | 0.00123663 | [-0.0036597002213437963, 0.007276721712690804] | [-0.003509333869809639, 0.008486414741154228] |
| `timing_shuffle_minus_ec_only` | `ca1_target_margin` | -2.75715e-05 | [-3.258495006644142e-05, -2.2611020870180866e-05] | [-6.023323426798015e-05, -1.8658975303193602e-06] |
| `timing_shuffle_minus_ec_only` | `ca1_top_score_spread` | 2.65205e-05 | [2.1841746696596813e-05, 3.133423374266029e-05] | [9.400958746426845e-08, 6.098093061836137e-05] |
| `masked_replay_minus_ec_only` | `expected_recall_at_1` | 0.000145221 | [-0.002602604078806793, 0.004754426652401571] | [-0.003041275062656642, 0.005461074561403512] |
| `masked_replay_minus_ec_only` | `expected_reciprocal_rank` | -0.000398236 | [-0.003916869992024221, 0.0044654073429060605] | [-0.004822825721409183, 0.005366196962860013] |
| `masked_replay_minus_ec_only` | `expected_rank` | 0.133333 | [-0.23231770833333334, 0.5312760416666668] | [-0.29182291666666665, 0.7250520833333335] |
| `masked_replay_minus_ec_only` | `target_margin` | -0.00239269 | [-0.0029920443631796696, -0.001827510896867615] | [-0.007539293365839246, 0.000282625960401892] |
| `masked_replay_minus_ec_only` | `query_latency_ms` | -37.1438 | [-57.43507966909187, -17.68605124548069] | [-201.63024556832406, 85.24123644072135] |
| `masked_replay_minus_ec_only` | `ca3_expected_recall_at_1` | 0.000145221 | [-0.002572374215620515, 0.004924043967423902] | [-0.003160154325450378, 0.005539173454469509] |
| `masked_replay_minus_ec_only` | `ca3_expected_reciprocal_rank` | -0.000398236 | [-0.0039083441534654316, 0.00459173941269014] | [-0.004818092068064997, 0.005454336096752153] |
| `masked_replay_minus_ec_only` | `ca3_target_margin` | -0.00239269 | [-0.0030031490100472804, -0.0018053708628841614] | [-0.007405575871749409, 0.00027980939716312005] |
| `masked_replay_minus_ec_only` | `ca3_cue_expected_recall_at_1` | 0.000120855 | [-0.002632531013698777, 0.004773786220023887] | [-0.0031561884144120974, 0.005373355263157899] |
| `masked_replay_minus_ec_only` | `ca3_cue_expected_reciprocal_rank` | -0.000486989 | [-0.003970424833628635, 0.004307031016247163] | [-0.004827470181794075, 0.005113323025650233] |
| `masked_replay_minus_ec_only` | `ca3_cue_target_margin` | -0.00154249 | [-0.001933277424670432, -0.0011646510122410541] | [-0.004776512476459509, 0.00010710922787193904] |
| `masked_replay_minus_ec_only` | `ca3_early_expected_recall_at_1` | -4.08607e-05 | [-0.003158783753253325, 0.004922311663574] | [-0.004210526315789473, 0.004678620964805178] |
| `masked_replay_minus_ec_only` | `ca3_early_expected_reciprocal_rank` | 1.93194e-05 | [-0.004117398186490767, 0.00536200796764467] | [-0.0043620089752293536, 0.005912099317339353] |
| `masked_replay_minus_ec_only` | `ca3_early_post_cue_target_margin` | -0.00147834 | [-0.0017625941619585648, -0.0011770097693031979] | [-0.004339703978342741, 0.00012831038135593332] |
| `masked_replay_minus_ec_only` | `ca3_late_expected_recall_at_1` | 0 | [-0.0031555989583333336, 0.005034830729166668] | [-0.004123589409722222, 0.00490451388888889] |
| `masked_replay_minus_ec_only` | `ca3_late_expected_reciprocal_rank` | 1.87778e-05 | [-0.003988315665208452, 0.005437216180052512] | [-0.004413701510175513, 0.005499879176773636] |
| `masked_replay_minus_ec_only` | `ca3_late_post_cue_target_margin` | -6.01264e-05 | [-7.683237125792937e-05, -4.368828292227395e-05] | [-0.00018690726745467366, 1.6137966540523437e-05] |
| `masked_replay_minus_ec_only` | `dg_expected_recall_at_1` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `dg_expected_reciprocal_rank` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `dg_target_margin` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `ca1_expected_recall_at_1` | 0.000438596 | [-0.0019241108036852279, 0.004819700158515949] | [-0.0030026270939099886, 0.005238865057944006] |
| `masked_replay_minus_ec_only` | `ca1_expected_reciprocal_rank` | 0.000434028 | [-0.0018971813045470189, 0.0046948712502936] | [-0.002727358848334382, 0.005051737621795877] |
| `masked_replay_minus_ec_only` | `ca1_target_margin` | -8.94505e-06 | [-1.1556489431159735e-05, -6.1932228671292965e-06] | [-2.761553083438691e-05, 1.3038032388079725e-06] |
| `masked_replay_minus_ec_only` | `ca1_top_score_spread` | 9.25203e-06 | [7.0637844100740536e-06, 1.1503334951619104e-05] | [-7.301858149677254e-07, 2.9256714188166433e-05] |

