# Prompt appendix source audit

Generated from the current workspace on 2026-09-24. Static prompt wording is extracted from Python AST nodes or text files; no repository modules were imported or model calls made. Dynamic values are replaced by `<<...>>`; Python `.format` escapes are resolved to literal JSON braces. The printed text is a reproducibility appendix for the current source snapshot, not a claim that all historical runs archived identical immutable templates.

## Source files

- `configs/domain_baselines/author_system.txt` — SHA256 `7c378410e413726176c4ab13c2381b60b3bee74658cdd4ff7ab0055eeb1abc72`
- `configs/domain_baselines/math.txt` — SHA256 `9588ba60afcdf47b9f63cf297936eac93f1e7b67c6559c80eb9e7508390bb414`
- `configs/domain_baselines/qa.txt` — SHA256 `730f2e2233939a2fea3c198b762c46b312fac56ddf4450474c13e410aa6427dc`
- `configs/domain_baselines/spreadsheet.txt` — SHA256 `e3304906f63dd1301a4827c73590c4abebcbba2239b914e484c9fb7c3ecf7581`
- `configs/domain_baselines/text_adapter.txt` — SHA256 `9a4b6d2596ae58e82034312316eff657ecb0791e7bb01bac85cf2a422bb74ca0`
- `configs/model_extension.json` — SHA256 `1d3349d145c4afdf7e5bd14a0f5f742cf08780a48bc42355898cc69ebfcc26f5`
- `prompt2skill/agents/data_agent1.py` — SHA256 `c09e9d8592bf9cb0aee49020e5da2980cb6267c317e1ffd52ac3cc5a07aec7c0`
- `prompt2skill/agents/tools.py` — SHA256 `27cb871097521c6be67701fe7ca3a2b1f1d3d292f38652f3bb06073985b853e6`
- `prompt2skill/harness/agents/data-agent.md` — SHA256 `a1d8ec56bec6b719931c27b639dc41547c8c166fdf44e84ca1c1c95e184cc07f`
- `prompt2skill/operators/draft.py` — SHA256 `9ef4185d00e20c2c3a305127c0e2e44a112ce52badf72fe07c7ec332840c50fe`
- `scripts/closedloop_auto.py` — SHA256 `229f4e673a9f466857ef942dc954ba19ba563d2dcc926bf648fd2862b6fe1a9c`
- `scripts/closedloop_qa_v2.py` — SHA256 `e7219bcd28b1a954b6036e7a60561bb9423d0582f678182168d778c78bc22756`
- `scripts/closedloop_sb.py` — SHA256 `ca124fa74f037e7079dee8a8f34f14d3ca6f6f6e61c9f5710c3c8f6dd27947db`
- `scripts/paper_ablations.py` — SHA256 `69735a26f406e6ce8d3bdee42dfefe3ad2a27c43ac2c57c636b0349c327f9c50`

## Listings

- **SearchQA: task description** — `scripts/closedloop_qa_v2.py:44-44`; rendered SHA256 `7ea8842e92fbc08a0a10272ffef408e0c58c72f2179570da834ab843ffd7903f`. Literal text.
- **SQuAD: task description** — `configs/model_extension.json:1-26`; rendered SHA256 `9f7fb7a7a35c2abeda036d60780e997f5113dd4e841c690f64b8375949e62e53`. 
- **AIME: task description** — `configs/model_extension.json:1-26`; rendered SHA256 `1b79590658fb4975df1ea96c6ac872816c2d5bc7a30f72a85f4f247a83cae444`. 
- **SpreadsheetBench: task description** — `scripts/closedloop_sb.py:39-45`; rendered SHA256 `9da538f7d8e8d47036f952dd9f77d15dbe630e45c13a71d85882410ec782cf24`. Literal text.
- **Task setup** — `scripts/closedloop_auto.py:41-68`; rendered SHA256 `1713b6938920b6eeb517cb15acad1e29ef5e455eebe6ceb74cb05922c7b8095c`. Python format fields shown as <<...>>.
- **Dataset task-category selection** — `scripts/closedloop_auto.py:294-300`; rendered SHA256 `fd0fc87d1d1c99141a056315f2c7e638fe2484ec7188dfe66332832495410746`. Static text preserved; AST expressions shown as <<...>>.
- **Hypothetical dataset description and search phrases** — `prompt2skill/agents/tools.py:681-687`; rendered SHA256 `7bf4753385fdbbe281c42b07a4e20ac7b83d5b5f52bf629a1f7633322cb2d5a0`. Static text preserved; AST expressions shown as <<...>>.
- **Source relevance and column selection** — `prompt2skill/agents/tools.py:548-557`; rendered SHA256 `4eb389b03d6a7d1eb3b0b2ee87e8225da829bc457ba4152f084c8a362dccf256`. 
- **Converted-item compatibility report** — `scripts/closedloop_auto.py:395-413`; rendered SHA256 `0cf97d3cf217d6323bf8609058eba7d78d24f0efd81ea061e0294b082ba0f474`. Static text preserved; AST expressions shown as <<...>>.
- **Text-item generation** — `scripts/closedloop_auto.py:129-147`; rendered SHA256 `d8c558fc33ee52fff903a4dc2e3be92856ac746d0343e396b1e5ec178760494a`. Python format fields shown as <<...>>.
- **Generation: empty-example fallback** — `scripts/closedloop_auto.py:746-751`; rendered SHA256 `611eb09cf7fe7e9d279eaa1c18f955a8c000b99c21663d475bb9425115ebda03`. 
- **Automatic text loop: direct reflective editing** — `scripts/closedloop_auto.py:102-127`; rendered SHA256 `0134e77606595a3e86cea957692fb602be591a5041ae770ec4cc45af5a59acf9`. Python format fields shown as <<...>>.
- **Automatic text loop: diagnosis** — `scripts/closedloop_auto.py:70-88`; rendered SHA256 `5a7e6f5752e7fb9922e409634de825b5cd82a5dd4becb64ec3d3b9fcceff7930`. Python format fields shown as <<...>>.
- **Automatic text loop: target-model rewriting** — `scripts/closedloop_auto.py:90-100`; rendered SHA256 `d4214482d856ad831fcb097d8c14641b4016f2ac200e3f6720d802153008a5db`. Python format fields shown as <<...>>.
- **SearchQA: initial skill** — `scripts/closedloop_qa_v2.py:45-46`; rendered SHA256 `167d9519055384389b01e43ec2c6a948f17247c07ecd75b3892030578d3f9a9d`. Literal text.
- **SearchQA: diagnosis** — `scripts/closedloop_qa_v2.py:88-105`; rendered SHA256 `0d895e9f101972fe7812b14ae41791c0b0f44d35cecd2e63495e89d71c1e96dd`. Python format fields shown as <<...>>.
- **SearchQA: target-model rewriting** — `scripts/closedloop_qa_v2.py:107-118`; rendered SHA256 `f9c4d4928a8b3cf754f32af2659c9ab150db2d708b9fb56e6eba4bd546095662`. Python format fields shown as <<...>>.
- **SearchQA: direct reflective editing** — `scripts/closedloop_qa_v2.py:120-145`; rendered SHA256 `7907fc2f222a014c5b5184e434dc83e6140fad2326e3f9b0d863c320f2cbcb9b`. Python format fields shown as <<...>>.
- **Spreadsheet task setup: system message** — `prompt2skill/agents/data_agent1.py:24-49`; rendered SHA256 `2b854822c772e8e5618fa2ac5d1342a9b80a6ab255465f107e1c70333bec1091`. Literal text.
- **Spreadsheet task setup: user message** — `prompt2skill/agents/data_agent1.py:144-145`; rendered SHA256 `706673bb404f8ef481b7bd3c93e768ebc351028899511b9109a5d709be2bfa20`. Static text preserved; AST expressions shown as <<...>>.
- **Spreadsheet specification check: system message** — `prompt2skill/agents/data_agent1.py:126-134`; rendered SHA256 `720ad4ec539569fd9c2ad774d879b0f0279eded64eff9bc1b84ed2eb18266c9d`. Literal text.
- **Spreadsheet specification check: user message** — `prompt2skill/agents/data_agent1.py:155-156`; rendered SHA256 `0af8d0498612c1b5bc1828ab371b63b0f91e35dbbd76a4157bcc7e71f5bb7f60`. Static text preserved; AST expressions shown as <<...>>.
- **Spreadsheet data-agent instructions** — `prompt2skill/harness/agents/data-agent.md:1-77`; rendered SHA256 `03ecb5e0775d2778ec7c25c3c696be76dc78ee43792e701dee0658f88e95a878`. YAML metadata removed exactly as harness loader does.
- **Spreadsheet generation session request** — `scripts/closedloop_sb.py:206-214`; rendered SHA256 `d7c146fa00095e103846b2e2fb48946f0598015be46536f184d259bfc859a1ab`. 
- **Spreadsheet generation: optional failure feedback** — `scripts/closedloop_sb.py:330-332`; rendered SHA256 `189c10603052e21c2133297d155e243fb5818d6c33ce6d4a7becadc78c5ff923`. 
- **Spreadsheet: minimal initial skill** — `scripts/closedloop_sb.py:47-49`; rendered SHA256 `0f88d905a32c3b1b7c1a18c7e929999765c0afa53cb15b5989d125021cbeac2d`. Literal text.
- **Data-informed draft: system message** — `prompt2skill/operators/draft.py:10-16`; rendered SHA256 `88bbd0e1171c39f2dd6c7d47ef3f644f7767df73428601bc3cc2468921168094`. Literal text.
- **Data-informed draft: user message** — `prompt2skill/operators/draft.py:18-26`; rendered SHA256 `eb73ff12f9d225b5123e98c1f8daead73ca5266dfa03c8d6beb95c5303a55b79`. Python format fields shown as <<...>>.
- **Spreadsheet: direct reflective editing** — `scripts/closedloop_sb.py:53-77`; rendered SHA256 `6fa7d564a9a16861c5a965f05694fbf8e618ff4a9c0cfc13f800490cbc0e7a1a`. Python format fields shown as <<...>>.
- **Optional-example setup: consistency suffix** — `scripts/paper_ablations.py:305-308`; rendered SHA256 `07fdaf443de87292eac6be54e47ebdd2b8b5dd64c98976094371e5eb40af7888`. 
- **Optional-example setup: demonstration suffix** — `scripts/paper_ablations.py:310-313`; rendered SHA256 `7b807eaaff738264a35bf11a8714f05b9a34e571612c7ab2a6302bbebf6f8923`. 
- **Optional-example acquisition: search-query proposal** — `scripts/paper_ablations.py:334-339`; rendered SHA256 `18760b4c83dc1e4ddb988023372e599b52b22074de1acf048594cb514c339a1e`. Static text preserved; AST expressions shown as <<...>>.
- **Optional-example acquisition: column selection** — `scripts/paper_ablations.py:407-412`; rendered SHA256 `c67a158b911805ede30283cb841417e4ad226070f1e9edc2bb112b7e58a01651`. Static text preserved; AST expressions shown as <<...>>.
- **Optional-example acquisition: compatibility report** — `scripts/paper_ablations.py:424-432`; rendered SHA256 `2ed6a8f0ce690cca810cdec02787b5464f36149bbcb9c9ab49a6e622c3f244bf`. Static text preserved; AST expressions shown as <<...>>.
- **Baseline authoring: system message** — `configs/domain_baselines/author_system.txt:1-5`; rendered SHA256 `518db16fcbd61870602f108401f7d6e042dd0decbdcff98f0b495a997172be0e`. 
- **Baseline authoring: factual QA and reading comprehension** — `configs/domain_baselines/qa.txt:1-2`; rendered SHA256 `53e80097a44a05f62aa501a68e52aefe42362c2adac25eb622a292f0f9b4be47`. 
- **Baseline authoring: mathematics** — `configs/domain_baselines/math.txt:1-2`; rendered SHA256 `eb27cf2b2da5b762ccd250677229ede06d4fbab969bfa64b071c38d85d17854b`. 
- **Baseline authoring: spreadsheets** — `configs/domain_baselines/spreadsheet.txt:1-2`; rendered SHA256 `109ace0ae3e8d2ebe72b9cb67a45ea8df4833d5ff1a816d93c4bf73dc6841e59`. 
- **Shared output-format adapter for fixed text skills** — `configs/domain_baselines/text_adapter.txt:1-1`; rendered SHA256 `533d8f8afb4509d083511069e528b7793d1fe8e2d75a1ed8fcab8d676bc6cfd2`. 

## Scope and implementation qualifications

- SearchQA main runner hardcodes the Jeopardy bank and seed; it does not derive both through SPEC_PROMPT. Automatic SQuAD/AIME setup and spreadsheet setup have different schemas.
- Main reflection mapping: Qwen SearchQA uses diagnostic workdirs; Llama launch config specifies diagnose_mode=true. Haiku/GPT SearchQA launch scripts use direct mode. SQuAD/AIME launches use direct mode. This is launch-path provenance; main state.json does not retain all mode flags.
- The optional-example wrapper adds both consistency and example suffixes; unmodified AutoLoop derive_spec has no examples argument. Its source-discovery wrapper also differs, hence separate listings.
- AutoLoop uses select_dataset_columns followed by deterministic map_rows; make_transform_plan/transform_rows_with_plan exist as CodeAgent tools but are not part of that automatic text path, so are not represented as universal mandatory prompts.
- Seed skill is absent from the synthesis authoring prompt but used in source answerability and synthesized-item screening. A correct seed/probe answer is a heuristic screen, not proof that a reference is true.
- Existing AutoLoop synthesize_items falls back from empty train to frozen_val for format examples. Do not claim universal content isolation of selection items from every construction stage without qualifying this fallback.
- Spreadsheet CodeAgent has dynamically assembled smolagents system/tool wrappers. This appendix reproduces repository-authored application prompts, not a fake static full transcript. The agent body is prompt2skill/harness/agents/data-agent.md, not the different AGENT_INSTRUCTIONS constant in data_agent1.py.
- Spreadsheet initial draft is pre-existing, data-informed; draft.py templates are supplied to explain that path. The appendix does not imply task-only initialization for every main-table spreadsheet artifact.
- Original prompt phrase held-out in text reflection listings describes reflection data, not frozen terminal selection. This potentially confusing source wording is preserved verbatim and explained.
- Prompts and current source hashes are documented without API settings or secrets. No experiments were launched.
- Dependencies: tcolorbox with breakable support, fvextra; PTwoSPrompt accepts one title argument. Use a Unicode-capable monospaced font for source punctuation.

## Excluded optional paths

- Unused SearchQA patch-mode / SkillOpt-mode prompt variants, curriculum prompts, CodeAgent tools not established as executed, and agent library-generated tool catalogs are not claimed to be part of all reported main runs.
- The earlier general build_package_agentic AGENT_INSTRUCTIONS path is separate from closedloop_sb generation. Its application prompt is not substituted for the prompt actually loaded by the closed-loop spreadsheet runner.
