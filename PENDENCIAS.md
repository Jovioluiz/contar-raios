# Pendências

O que já foi feito, onde a investigação parou e o que falta. Estado em 24/11/2026.

## Feito

- **Detector (`contar_raios.py`):**
  - tempo calculado pela linha do obturador rolante;
  - pulsos que continuam no quadro seguinte ou estão se apagando não viram pulso novo;
  - eventos longos limitados pela regra das redes de detecção (até 0,5 s entre pulsos e 2 s de duração);
  - clarões localizados em metade do céu;
  - validação de canal mais tolerante a raios repetidos no mesmo ponto.
- **Quadros repetidos:** vídeos convertidos para mais fps repetem cada quadro, e cada cópia virava um pulso. O detector agora descarta quadros iguais ao anterior (`LIMIAR_REPETIDO`) e mede o tempo com o intervalo real. O JSON traz `quadros_repetidos`. No 18548120 os pulsos caíram de 53 para 42; o `video_exemplo` não mudou.
- **`marcar.py`:** marcação a mão, uma marca por piscada, com os tipos canal, clarão e dúvida.
- **`avaliar.py`:** compara em dois níveis:
  - **piscadas:** marca contra pulso, casando pelo quadro;
  - **relâmpagos:** marcas agrupadas pela regra do detector.
- **`anotacoes.csv`:** 24 vídeos marcados, com cerca de 600 marcas.

Última avaliação, antes da correção dos quadros repetidos:

| Nível | Precisão | Revocação |
|---|---|---|
| Relâmpagos | 98% | 69% |
| Piscadas | 44% | 45% |

## Em andamento: contagem de pulsos (piscadas)

1. **Rodar a avaliação completa com o detector novo** (`py avaliar.py`). A última tentativa foi interrompida por falta de memória no 11025478, então antes é melhor fechar outros programas ou fazer o item "Reduzir o uso de memória" abaixo. Os resultados em `videos/avaliacao/` e `videos/resultados/` ainda são do detector antigo.
2. **Clarões pequenos e distantes** (17119104, e provavelmente 10651233 e 3643825):
   - O que acontece: o clarão acende só 1 a 3 dos 6 setores, perto do horizonte, e a mediana da largura inteira não muda.
   - Já existe uma regra experimental em `experimentos/exp_local.py` (`faixas_locais`), ainda não testada. Ela aceita uma faixa num só setor, desde que surja de repente e se apague em até `LOCAL_APAGA` quadros.
   - Como testar: `py experimentos/banco.py experimentos/exp_local.py -v` e comparar com `py experimentos/banco.py -v`. Os parâmetros vêm das variáveis de ambiente `LOCAL_FATOR`, `LOCAL_LINHAS` e `LOCAL_APAGA`.
   - Risco: faróis e lanternas. Conferir os falsos positivos nos 4 vídeos sem raio.
3. **Pulsos picados num relâmpago longo** (18548120 em 14,0–14,8 s, 11025478): a luz oscila e cada subida vira pulso. Depois de tirar os quadros repetidos, ver quantos pulsos extras sobram, e se são piscadas reais que não foram marcadas.
4. **Conferir marcas do 17119104:** em vários quadros marcados como canal (0, 1, 3, 8, 17, 21, 26, 33…) o brilho não muda nada. Pode ser o canal continuando visível sem nova piscada. Rever no `marcar.py`.

## Calibração com as anotações (`calibrar.py`, a fazer)

- Testar combinações de parâmetros e medir precisão e revocação:
  - `--limiar`, `--gap-pulso-ms`, `--gap-raio-s`, `--max-duracao-s`, `--confirmar-em`;
  - os limites de forma do canal.
- Basear no `experimentos/banco.py`: ele guarda os perfis de cada vídeo uma vez (`experimentos/cache_perfis/`) e refaz só a contagem, em segundos.
- Separar os vídeos em dois grupos: um para ajustar e outro, nunca usado no ajuste, para conferir. Assim o detector não fica bom só nos vídeos marcados.

## Analisar os erros

- Olhar no `videos/avaliacao/avaliacao.csv` (piscadas) e no `avaliacao_relampagos.csv` os casos perdidos, extras, fundidos e divididos, e procurar padrões.

## Aprendizado de máquina (só com muitas marcações)

- Treinar um classificador "raio ou não" com as características de cada evento. Só vale a pena com centenas de relâmpagos marcados.

## Outras pendências do detector

- **Reduzir o uso de memória** de `ler_cinzas`/`validar_forma`. Elas guardam todos os quadros das janelas de validação em 648 linhas; o 11025478 passa de 1 GB.
- **Quadros repetidos na validação de canal:** `validar_forma` ainda lê os quadros repetidos, e 3 cópias de um quadro podem cumprir `MIN_QUADROS_CANAL`. É preciso passar a ela só os quadros mantidos.
- **Canais não confirmados:**
  - 5898221 em 6,8 s e 31,1 s: o canal fica aceso mais de 1,5 s; parece congelamento ou edição;
  - 11489658 no quadro 514: contraste de ~35, abaixo do mínimo de 40.

## Ferramentas em `experimentos/`

| Script | O que faz |
|---|---|
| `banco.py [modulo.py] [-v]` | banco de testes rápido da contagem de pulsos |
| `exp_local.py` | cópia do detector com a regra experimental de clarão pequeno |
| `diag_pulsos.py video t0 t1` | quadro a quadro: brilho, faixas, pulsos e marcas |
| `diag_setores.py video q0 q1` | resíduo de cada setor por quadro |
| `diag_canal.py video resultado.json t...` | por que um canal candidato foi recusado |
| `duplicados.py limiar` | mede quadros repetidos em cada vídeo |
| `comparar.py pasta` | compara resultados novos com `videos/resultados/` |

## Vídeos

Os vídeos (`videos/*.mp4`, cerca de 870 MB, alguns com mais de 100 MB) **não estão no repositório**, por causa do limite de tamanho do GitHub. Estão só neste computador. Para versioná-los, usar Git LFS ou outro armazenamento.
