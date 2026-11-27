# Referência offline da Observação v2

Os dois esquemas são do commit `069ad104fa5cf391951bfc77d827679ec72ea0aa`
de `jev-vampire-survivor-main`, em `contracts/`. São usados somente nos testes.

As duas amostras completas vêm de
`recordings/observation-validation-v2-live-20261127T042711.jsonl`, SHA-256
`210703fd510a7264320e7724ce23211b3ce2e2e926c99495aeb2aabf7c977f77`,
gravada no Windows com o plugin 0.18.3. `live-0280.json` é a sequência 280
da qual o handoff seleciona a posição `[10.865469, -12.041633]` e o timer
`0.11666262`. `live-0001.json` é a sequência 1, no menu, sem jogador.
Os recortes mantêm os campos do decodificador para validar os objetos reais
completos. Em testes do encoder, os campos de transporte, diagnóstico e
origem são alterados separadamente.
