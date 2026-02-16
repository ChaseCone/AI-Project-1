import numpy as np
import heapq
import matplotlib.pyplot as plt
import time
import os
import random

def ReadFile(filename):
    clauses = []
    maxVar = -1
    with open(filename, "r") as f:
        for line in f:
            if not line.strip():
                continue
            literals = line.strip().split()
            clause = []
            for curr in literals:
                varSting, sign = curr.split("_")
                varIndex = int(varSting[1:])
                maxVar = max(maxVar, varIndex)
                isPos = (sign == "pos")
                clause.append((varIndex, isPos))
            clauses.append(clause)
    return clauses, maxVar + 1


def Fitness(individual, clauses):
    satisfiedCount = 0
    for clause in clauses:
        clauseSatisfied = False
        for varIndex, isPos in clause:
            value = individual[varIndex]
            literalVal = value if isPos else not value
            if literalVal:
                clauseSatisfied = True
                break
        if clauseSatisfied:
            satisfiedCount += 1
    return satisfiedCount

def Generate(numVars):
    return [random.choice([True, False]) for _ in range(numVars)]


clauses, maxVar = ReadFile("3SAT_4_6.txt")
individual = Generate(maxVar)

print(individual)

satisfaction = Fitness(individual, clauses)

print (satisfaction)