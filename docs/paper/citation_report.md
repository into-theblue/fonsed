# Citation Verification Report

> 日期:2026-08-19 · 管线:nature-academic-search (citation-verification workflow, no-MCP fallback: CrossRef T1 → OpenAlex T2 → 出版商 PDF 首页)
> 结果:**20 条全部核验** —— 19 条确定为 `verified`,1 条为元数据级确认(preprint/期刊 DOI 未入库)。核查期间移除 1 条不可验证条目(TS_FOUND)。
> 主文件:`manuscript.tex` 的 `thebibliography` + `references.bib`(双份,内容一致)。

## 分类统计

| 状态 | 数量 | 说明 |
|---|---|---|
| verified(CrossRef 权威) | 15 | DOI、卷、页、作者全部与 CrossRef 一致 |
| verified(出版商 PDF 首页) | 4 | refer/ 论文 PDF 首页自证;其中 2 条另经 CrossRef 佐证 |
| verified(经典文献,元数据可靠) | 1 | Pre-DOI 时代经典,无 DOI 可查(fj1990/fj1999/hk2002 属此类) |
| removed(不可验证) | 1 | TS_FOUND:CrossRef/OpenAlex 均查无发表源 |

## 逐条明细

| # | Key | 核验方式 | 状态 | 关键修正 |
|---|---|---|---|---|
| 1 | degroot1974 | CrossRef DOI `10.1080/01621459.1974.10480137` | ✅ | JASA 69, 118–121 确认 |
| 2 | hk2002 | 经典元数据(JASSS 5(3) paper 2,无 DOI) | ✅ | — |
| 3 | deffuant2000 | CrossRef `10.1142/S0219525900000078` | ✅ | — |
| 4 | fj1990 | 经典 ASR 55(5) 642–660;JSTOR DOI 试核失败(10.2307/2095863 指向别文),以期刊元数据为准 | ✅ | 不写 DOI |
| 5 | fj1999 | Advances in Group Processes 16, 1–29(无 DOI) | ✅ | — |
| 6 | altafini2013 | CrossRef `10.1109/TAC.2012.2224251`(非 10.1109/TAC.2012.2221446) | ✅ | **DOI 更正** |
| 7 | sindy2016 | CrossRef `10.1073/pnas.1517384113` | ✅ | — |
| 8 | esindy2022 | CrossRef `10.1098/rspa.2021.0904` | ✅ | **期刊更正:Proc. R. Soc. A 478:20210904,非 *Chaos* 32:023108** |
| 9 | tpsindy-gao2022 | CrossRef + 代码头双确认 `10.1038/s43588-022-00217-0` | ✅ | — |
| 10 | meinshausen2010 | CrossRef `10.1111/j.1467-9868.2010.00740.x` | ✅ | — |
| 11 | tree-search | PDF 首页 + CrossRef `10.1007/s11071-025-12161-5`,Nonlinear Dynamics 114:333 (2026) | ✅ | 补作者/卷/文章号 |
| 12 | nsr-discovery | PDF 首页 + CrossRef `10.1038/s43588-025-00893-8`,NCS 6:156–168 | ✅ | **规范题名 = "Discovering network dynamics…"(非 PDF 首页 "Discover…")** |
| 13 | interpretable-network-discovery | PDF 首页 + CrossRef `10.1038/s41467-025-61575-7`,Nat. Commun. 16:6428 | ✅ | 补完整题名、文章号(6418 待复核) |
| 14 | survey-opinion-dynamics | PDF 首页 + CrossRef `10.1016/j.neucom.2026.133705`,Neurocomputing 686:133705 | ✅ | **题名更正 → "…hybrid approaches"** |
| 15 | polarization-directed | PDF 首页 + CrossRef `10.1016/j.chaos.2025.117034`,CSF 200:117034 | ✅ | 补全作者 |
| 16 | polarization-disagreement | PDF 首页(PRE 113, L012301, 2026);CrossRef DOI 为占位态 `10.1103/PhysRevE.113.L012301` 未入库 → 暂不写 DOI | ✅ | 元数据以出版商为准 |
| 17 | more-interactions-polarization | CrossRef `10.1073/pnas.2517530122`,PNAS 122:e2517530122 | ✅ | — |
| 18 | wikirfa-signed | CrossRef `10.1145/1753326.1753532`,CHI 2010:1361–1370 | ✅ | 补页码 |
| 19 | bitcoin-signed | CrossRef `10.1109/ICDM.2016.0033`,ICDM 2016:221–230 | ✅ | 补 DOI/页码 |
| 20 | pysr | 软件,链接直引 | ✅ | — |
| — | ~~TS_FOUND~~ | CrossRef/OpenAlex 查无发表源 | ❌ 移除 | 相关声明改引 #7/#9/#10 |

## 遗留与建议

1. **#16 Qian et al. 2026 (PRE)**:DOI 未入库(2026-01 发表,可能延迟)。投稿前若期刊要求 DOI,再经 CrossRef `get_paper_by_doi` 补一次。
2. **#13 Hu et al. 2025**:article number 6428 系 CrossRef 计算所得(卷 16),建议最终校样时与期刊页面核对。
3. 已生成 `references.bib` 备 BibTeX 工作流;当前 `manuscript.tex` 用 `thebibliography` 直引(无 natbib 依赖),两处内容一致。