import subprocess

# Abaixo o usuário deve marcar como True a técnica de prompt que deseja aplicar na execução do código.
# As demais devem permanecer como False
RODAR_COV = False
RODAR_COT = False
RODAR_FEW_SHOT = False
RODAR_QWEN_ISOLADO = True

def main():

    # CHAIN OF VERIFICATION (COV)
    if RODAR_COV:
        subprocess.run(["python", "cov/qwen_llm_cov_stage1.py"], check=True)
        subprocess.run(["python", "cov/qwen_vlm_cov_stage2.py"], check=True) 
        subprocess.run(["python", "cov/qwen_llm_cov_stage3.py"], check=True)

    # CHAIN OF THOUGHT
    if RODAR_COT:
        subprocess.run(["python", "cot/qwen_vlm_cot.py"], check=True)

    # FEW SHOT
    if RODAR_FEW_SHOT:
        subprocess.run(["python", "few_shot/qwen_vlm_few_shot.py"], check=True)
    
    if RODAR_QWEN_ISOLADO:
        subprocess.run(["python", "qwen_isolado/qwen_isolado.py"], check=True)
        subprocess.run(["python", "qwen_isolado/qwen_isolado_generico.py"], check=True)

    

if __name__ == "__main__":
    main()