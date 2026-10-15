# OSNet: código externo preservado

`osnet.py` foi baixado sem modificações do projeto oficial
https://github.com/KaiyangZhou/deep-person-reid/blob/master/torchreid/models/osnet.py .
A licença MIT original está em `OSNET_LICENSE`.

Os pesos OSNet x0.25 MSMT17 combineall foram baixados do repositório do autor:
https://huggingface.co/kaiyangzhou/osnet . Nome original:
`osnet_x0_25_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth`.

Não usamos o carregador de pesos do código externo. O experimento carrega apenas
tensores com `torch.load(..., weights_only=True)`, confere todas as chaves com
`strict=True` e executa em CPU. O manifesto dos embeddings registra hashes do
código, dos pesos e das detecções efetivamente usados.

O modelo foi treinado para identificação de pessoas, não para este campeonato.
Usá-lo não demonstra generalização para uniformes iguais ou oclusões de basquete;
isso precisa ser avaliado nos resultados locais.
