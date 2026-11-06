def write_to_log(filepath, role, text, index=""):

    with open(filepath, mode="a") as f:

        f.write(f"## {role} {index}\n")
        f.write(f"{text}\n\n")