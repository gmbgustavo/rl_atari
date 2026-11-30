# RL Atari — Space Invaders

Treine e avalie um agente PPO em **Space Invaders** para Atari 2600. O projeto usa Gymnasium e Stable-Baselines3, com o emulador Stella carregado como core Libretro. O repositório inclui um checkpoint pronto para testar o agente e assistir às partidas.

## Instalação

Na raiz do repositório, crie um ambiente virtual e instale as dependências (Python 3.13 foi usado na validação):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install stable-baselines3 gymnasium torch numpy pillow
```

Para exibir o jogo em uma janela com `--render`, instale também `pygame-ce`:

```bash
python -m pip install pygame-ce
```

Coloque sua ROM de Space Invaders em `roms/spaceinvaders.a26` ou passe o caminho do arquivo ao executar os scripts. As ROMs não são distribuídas neste repositório.

Os exemplos abaixo usam o core `cores/stella2014_libretro.so` para Linux x86-64. No Windows x86-64, crie e ative o ambiente no PowerShell com `py -m venv .venv` e `.\.venv\Scripts\Activate.ps1`, instale as mesmas dependências e use `cores/stella2014_libretro.dll` nos comandos.

## Jogar com um checkpoint

Para assistir a uma partida com o melhor checkpoint incluído no repositório:

```bash
python play_checkpoint.py cores/stella2014_libretro.so roms/spaceinvaders.a26 \
  --partidas 1 --render
```

Sem `--checkpoint`, o script usa `checkpoints/ppo_sinvaders_v2/best.zip` quando disponível. Para testar outro checkpoint PPO do Stable-Baselines3, passe `--checkpoint caminho/do/modelo.zip`. Checkpoints PyTorch `.pth` não são suportados.

Sem `--render`, as partidas rodam sem janela. Por padrão, são 10 partidas com sementes consecutivas, começando em `10000`; use `--semente` para mudar a primeira. Para o checkpoint incluído, o script amostra ações com semente fixa, como na avaliação do treino. Com `--deterministico`, o agente sempre escolhe a ação mais provável. Ao final, o script mostra média, mediana e pontuação máxima.

## Treinar

Para começar um treino do zero, use um diretório de saída novo:

```bash
python train_ppo.py cores/stella2014_libretro.so roms/spaceinvaders.a26 \
  --saida checkpoints/meu_treino --passos 500000
```

- Execute o mesmo comando novamente para retomar a partir de `latest.zip` e treinar por mais passos. Sem `--saida`, o script usa `checkpoints/ppo_sinvaders_v2`, que já contém o treino incluído no repositório.
- Para iniciar outro treino reaproveitando os pesos de um checkpoint PPO compatível, passe `--iniciar-de checkpoints/ppo_sinvaders_v2/best.zip` e use um diretório de saída sem `latest.zip`.
- Por padrão, o treino usa 4 emuladores em paralelo e avalia a política a cada 25.000 passos aproximadamente. Ajuste com `--ambientes` e `--avaliar-a-cada`. Os dois scripts aceitam `--device auto`, `--device cpu` ou `--device cuda`.
- `Ctrl+C` interrompe o treino e salva o progresso em `latest.zip`.

O diretório de saída guarda:

| Arquivo | Conteúdo |
| --- | --- |
| `latest.zip` | Checkpoint mais recente, usado para retomar o treino. |
| `best.zip` | Checkpoint com a maior pontuação média nas avaliações. |
| `avaliacoes.csv` | Histórico de avaliações: passos, média, mediana, máxima e referências. |

Cada avaliação usa 10 partidas com as mesmas sementes (`10000` a `10009`). No [histórico incluído](checkpoints/ppo_sinvaders_v2/avaliacoes.csv), o melhor checkpoint atingiu **1.290 pontos de média** após 24.998.048 passos, ante 151 da política aleatória e 374,5 da política que apenas atira.

## Como funciona

- [`stella.py`](stella.py) carrega o core Libretro, envia os comandos do controle e lê os frames e o estado do jogo na RAM do Atari.
- [`space_invaders_env.py`](space_invaders_env.py) oferece seis ações: ficar parado, mover para a esquerda ou direita, e cada uma dessas opções com tiro. No ambiente atual, cada ação dura quatro frames do emulador, e a observação empilha quatro imagens de 84 × 84 em tons de cinza. Cada partida termina no fim do jogo ou após 1.800 ações.
- [`train_ppo.py`](train_ppo.py) treina uma política convolucional com PPO. A recompensa é o aumento do placar, dividido por 100 durante o treino; as avaliações registram os pontos brutos.
- [`play_checkpoint.py`](play_checkpoint.py) carrega a política salva e executa partidas para avaliação ou visualização.

## Licença

GNU General Public License v3.0. Consulte o arquivo [LICENSE](LICENSE).
