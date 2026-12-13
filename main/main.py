# 版本号2.7.0.0
from math import tanh


def main(NeuralConfigDatabase, SynapsesDatabase, NeuralStateDatabase, Input):

    print(Input)

    # ── 兼容层：把老数据库里的字符串哨兵 "NOT Activate" 转成数值 0 ──
    for i in NeuralStateDatabase:
        y = NeuralStateDatabase[i]["y"]
        if not isinstance(y, (int, float)) or y == 0:
            NeuralStateDatabase[i]["y"] = 0

    pending_tasks = []
    for i in NeuralStateDatabase:
        if NeuralStateDatabase[i]["y"] != 0:
            pending_tasks.append(i)

    task_dispatch_list = {}
    if pending_tasks:
        for i in pending_tasks:
            for j in SynapsesDatabase:
                targets = SynapsesDatabase[j]["Connection Target"]
                if i not in targets:
                    continue
                synapse_type = SynapsesDatabase[j].get("Type", "bidirectional synapse")
                if synapse_type == "unidirectional synapse":
                    if i != targets[1]:
                        continue
                    Transmitted_Object = targets[0]
                else:
                    Transmitted_Object = next(x for x in targets if x != i)
                Transmitted_Number = SynapsesDatabase[j]["Weight"] * NeuralStateDatabase[i]["y"]
                if Transmitted_Object in task_dispatch_list:
                    task_dispatch_list[Transmitted_Object] += Transmitted_Number
                else:
                    task_dispatch_list[Transmitted_Object] = Transmitted_Number

    for i in NeuralConfigDatabase:
        if ("Input" in NeuralConfigDatabase[i]["IP"]) and (Input == NeuralConfigDatabase[i]["IP"][1]) and (Input != "<blank>"):
            if i in task_dispatch_list:
                task_dispatch_list[i] += 1
            else:
                task_dispatch_list[i] = 1

    pending_changes = {}
    for i in task_dispatch_list:
        pending_changes[i] = (tanh(task_dispatch_list[i] - NeuralConfigDatabase[i]["bias"]) + 1) / 2

    for i in pending_tasks:
        if i not in pending_changes:
            pending_changes[i] = 0

    for i in pending_changes:
        NeuralStateDatabase[i]["y"] = pending_changes[i]

    return NeuralConfigDatabase, NeuralStateDatabase, SynapsesDatabase
